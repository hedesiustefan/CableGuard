"""Train and calibrate the M1 background autoencoder on the ten Marlinks-NS day splits."""

import argparse
import json
import platform
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from cableguard.common.constants import FEATURE_BANDS, FEATURE_CHANNELS
from cableguard.etl.dataset import STD_FLOOR, Fold, ProcessedDataset, data_dir, sha256
from cableguard.etl.etl import NOISY_CHANNELS, QUIET_DISTANCE_M, fold_stats
from training.m1.cnn import save

SEED = 42
BATCH_SIZE = 64
EPOCHS = 20
PATIENCE = 3
LEARNING_RATE = 0.001
TOP_CHANNELS = 13
PERCENTILE = 99
GROUPS = ("background", "vessel")


class Windows(Dataset):
    """Read only the selected rows of each daily memory map."""

    def __init__(self, dataset: ProcessedDataset, days: list[str], *, background_only: bool):
        self.shards = {day: dataset.day(day) for day in days}
        rows = dataset.windows[dataset.windows.day.isin(days)]
        if background_only:
            rows = rows[rows.distance_m > QUIET_DISTANCE_M]
        self.index = list(rows[["day", "row", "distance_m"]].itertuples(index=False, name=None))
        if not self.index:
            raise ValueError(f"No eligible windows for {days}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        day, row, distance = self.index[index]
        return self.shards[day][row].copy(), np.float32(distance)


def background_stats(dataset: ProcessedDataset, day: str) -> np.ndarray:
    """Match the ETL's sufficient statistics, excluding every vessel window."""
    windows = Windows(dataset, [day], background_only=True)
    sums = np.zeros((3, FEATURE_BANDS), dtype=np.float64)
    for batch, _ in DataLoader(windows, batch_size=BATCH_SIZE):
        values = batch.numpy()
        sums[0] += len(values) * FEATURE_CHANNELS
        sums[1] += values.sum(axis=(0, 1), dtype=np.float64)
        sums[2] += np.square(values, dtype=np.float64).sum(axis=(0, 1))
    return sums


class Autoencoder(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.maximum(std, STD_FLOOR), dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 2, 4, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(8, 1, 4, stride=2, padding=1),
        )

    def forward(self, normalized: torch.Tensor) -> torch.Tensor:
        # Pad to 248 channels for two halvings, then discard the padded row.
        padded = F.pad(normalized.unsqueeze(1), (0, 0, 0, 1))
        return self.decoder(self.encoder(padded))[:, 0, :FEATURE_CHANNELS]

    def squared_error(self, windows: torch.Tensor) -> torch.Tensor:
        normalized = (windows - self.mean) / self.std
        return (self(normalized) - normalized).square()


def window_errors(squared: torch.Tensor) -> torch.Tensor:
    channels = squared.mean(dim=-1)
    return channels.topk(TOP_CHANNELS, dim=-1).values.mean(dim=-1)


@dataclass(frozen=True)
class Scores:
    error: np.ndarray
    percentile: np.ndarray
    flagged: np.ndarray


class Scorer:
    """Apply one fold's frozen model and empirical background calibration to raw ETL windows."""

    def __init__(self, model: Autoencoder, reference: np.ndarray):
        self.model = model.eval()
        self.reference = np.sort(reference)
        if not len(self.reference) or not np.isfinite(self.reference).all():
            raise ValueError("Invalid background calibration")
        self.cutoff = float(np.percentile(self.reference, PERCENTILE))

    @classmethod
    def load(cls, path: Path, device: torch.device | str = "cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        weights = state["model"]
        model = Autoencoder(weights["mean"].numpy(), weights["std"].numpy())
        model.load_state_dict(weights)
        return cls(model.to(device), state["reference"].numpy())

    def calibrate(self, errors: np.ndarray) -> Scores:
        if not np.isfinite(errors).all():
            raise ValueError("Non-finite reconstruction error")
        ranks = np.searchsorted(self.reference, errors, side="right")
        return Scores(errors, 100.0 * ranks / len(self.reference), errors > self.cutoff)

    @torch.inference_mode()
    def score(self, windows: np.ndarray | torch.Tensor) -> Scores:
        if isinstance(windows, np.ndarray) and not windows.flags.writeable:
            windows = windows.copy()
        batch = torch.as_tensor(windows, device=self.model.mean.device, dtype=torch.float32)
        if batch.ndim == 2:
            batch = batch.unsqueeze(0)
        if batch.ndim != 3 or batch.shape[1:] != (FEATURE_CHANNELS, FEATURE_BANDS):
            raise ValueError("Expected one or more 247 × 100 DAS windows")
        return self.calibrate(window_errors(self.model.squared_error(batch)).cpu().numpy())


def train_epoch(model, loader, optimizer):
    model.train()
    for windows, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = model.squared_error(windows.to(model.mean.device)).mean()
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    errors = []
    total = 0.0
    for windows, _ in loader:
        squared = model.squared_error(windows.to(model.mean.device))
        total += squared.mean(dim=(1, 2)).sum().item()
        errors.append(window_errors(squared).cpu().numpy())
    loss = total / len(loader.dataset)
    if not np.isfinite(loss):
        raise ValueError("Non-finite validation loss")
    return loss, np.concatenate(errors)


def evaluate(scorer: Scorer, loader: DataLoader) -> dict:
    """Keep only aggregate counts, using one percentage point per histogram bin."""
    counts = {group: np.zeros(100, dtype=np.int64) for group in GROUPS}
    flagged = dict.fromkeys(GROUPS, 0)
    for windows, distance in loader:
        scores = scorer.score(windows)
        background = distance.numpy() > QUIET_DISTANCE_M
        for group, mask in zip(GROUPS, (background, ~background), strict=True):
            counts[group] += np.histogram(scores.percentile[mask], bins=100, range=(0, 100))[0]
            flagged[group] += int(scores.flagged[mask].sum())
    return {
        group: {"count": int(bins.sum()), "flagged": flagged[group], "histogram": bins.tolist()}
        for group, bins in counts.items()
    }


def fit(dataset, fold: Fold, directory, device, identity, sums):
    path = directory / f"fold-{fold.fold}.pt"
    result = path.with_suffix(".json")
    if result.exists():
        cached = json.loads(result.read_text())
        if cached["identity"] != identity or cached["day"] != fold.test_day:
            raise ValueError(f"Incompatible results in {result}")
        return cached["scores"]

    torch.manual_seed(SEED + fold.fold)
    model = Autoencoder(*fold_stats(sums, fold.train_days)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train = Windows(dataset, fold.train_days, background_only=True)
    validation = DataLoader(Windows(dataset, [fold.val_day], background_only=True), batch_size=BATCH_SIZE)
    start, best_epoch, best_loss = 0, 0, float("inf")
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(f"Incompatible checkpoint in {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_epoch, best_loss = state["epoch"], state["best_epoch"], state["best_loss"]
        best, reference = state["best"], state["reference"]

    for epoch in range(start + 1, EPOCHS + 1):
        if epoch - 1 - best_epoch >= PATIENCE:
            break
        generator = torch.Generator().manual_seed(SEED + fold.fold * EPOCHS + epoch)
        loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
        train_epoch(model, loader, optimizer)
        loss, errors = validate(model, validation)
        if loss < best_loss:
            best_epoch, best_loss = epoch, loss
            best, reference = deepcopy(model.state_dict()), torch.from_numpy(errors)
        save(
            path,
            {
                "identity": identity,
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best": best,
                "best_epoch": best_epoch,
                "best_loss": best_loss,
                "reference": reference,
            },
        )
        print(f"Fold {fold.fold} epoch {epoch} validation MSE {loss:.5f} best epoch {best_epoch}", flush=True)

    model.load_state_dict(best)
    scorer = Scorer(model, reference.numpy())
    save(directory / f"scorer-{fold.fold}.pt", {"model": best, "reference": reference})
    test = DataLoader(Windows(dataset, [fold.test_day], background_only=False), batch_size=BATCH_SIZE)
    scores = evaluate(scorer, test)
    scores.update(
        best_epoch=best_epoch,
        validation_loss=best_loss,
        cutoff=scorer.cutoff,
        training_windows=len(train),
        calibration_windows=len(reference),
    )
    save(result, {"identity": identity, "day": fold.test_day, "scores": scores})
    return scores


def check_dataset(dataset: ProcessedDataset) -> list[Fold]:
    if bad := dataset.verify():
        raise ValueError(f"Failed dataset verification: {bad}")
    if dataset.manifest["channels_dropped"] != list(NOISY_CHANNELS):
        raise ValueError("Unexpected channel mapping")
    days = set(dataset.days)
    folds = dataset.folds()
    if len(days) != 10 or len(folds) != 10 or {f.test_day for f in folds} != days:
        raise ValueError("Expected ten distinct held-out days")
    if {f.fold for f in folds} != set(range(10)):
        raise ValueError("Expected fold numbers 0 through 9")
    for fold in folds:
        split = [*fold.train_days, fold.val_day, fold.test_day]
        if len(split) != 10 or set(split) != days:
            raise ValueError(f"Overlapping or missing days in fold {fold.fold}")
    return folds


def run(dataset: ProcessedDataset, directory: Path, device: torch.device) -> dict:
    folds = check_dataset(dataset)
    torch.backends.cudnn.deterministic = True
    identity = {
        "source_md5": dataset.manifest["source_md5"],
        "files": dataset.manifest["sha256"],
        "code": sha256(Path(__file__)),
        "folds": [asdict(fold) for fold in folds],
        "runtime": {
            "Python": platform.python_version(),
            "PyTorch": str(torch.__version__),
            "NumPy": np.__version__,
            "pandas": pd.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "CUDA": torch.version.cuda,
        },
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "patience": PATIENCE,
        "lr": LEARNING_RATE,
        "background_beyond_m": QUIET_DISTANCE_M,
        "top_channels": TOP_CHANNELS,
        "percentile": PERCENTILE,
    }
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "run.json"
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError("Run settings changed. Choose a new output directory.")
    save(metadata, identity)
    print("Computing background statistics for each day", flush=True)
    sums = {day: background_stats(dataset, day) for day in dataset.days}
    results = {fold.test_day: fit(dataset, fold, directory, device, identity, sums) for fold in folds}
    return {"run": identity, "days": results}


def smoke(dataset, device):
    fold = dataset.folds()[0]
    torch.manual_seed(SEED)
    train = Windows(dataset, fold.train_days, background_only=True)
    validation = Windows(dataset, [fold.val_day], background_only=True)
    batch = next(iter(DataLoader(train, batch_size=BATCH_SIZE)))
    values = batch[0].numpy()
    model = Autoencoder(values.mean(axis=(0, 1)), values.std(axis=(0, 1))).to(device)
    train_epoch(model, [batch], torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE))
    subset = Subset(validation, range(min(BATCH_SIZE, len(validation))))
    loss, reference = validate(model, DataLoader(subset, batch_size=BATCH_SIZE))
    scorer = Scorer(model, reference)
    print(f"Smoke check on {device} | validation MSE {loss:.5f} | cutoff {scorer.cutoff:.5f}")


def main():
    from training.m1.anomaly_report import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=data_dir() / "m1" / "autoencoder")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab.")
    dataset = ProcessedDataset()
    device = torch.device(args.device)
    if args.smoke:
        smoke(dataset, device)
    else:
        report(dataset, run(dataset, args.output, device), args.output)


if __name__ == "__main__":
    main()
