"""Train M1 on single DAS windows and evaluate each held-out day once."""

import argparse
import json
import platform
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from cableguard.etl.dataset import Fold, ProcessedDataset, data_dir, sha256
from cableguard.etl.etl import N_CHANNELS, NOISY_CHANNELS
from cableguard.simulator.geometry import CABLE_LENGTH_M
from training.m1.features import THRESHOLD_M

SEED = 42
BATCH_SIZE = 64
EPOCHS = 20
PATIENCE = 3
LEARNING_RATE = 0.001


class Windows(Dataset):
    """Keep shards on disk and copy only the requested windows from read-only maps."""

    def __init__(self, dataset: ProcessedDataset, fold: Fold, days: list[str]):
        self.shards = {day: dataset.day(day) for day in days}
        rows = dataset.windows[dataset.windows.day.isin(days)]
        self.index = list(rows[["day", "row", "distance_m"]].itertuples(index=False, name=None))
        self.mean, self.std = dataset.normalization(fold)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        day, row, distance = self.index[index]
        window = self.shards[day][row]
        return ((window - self.mean) / self.std).astype(np.float32, copy=False), np.float32(distance)


class M1(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs, stride in [(1, 8, 2), (8, 16, 2), (16, 32, 5)]:
            layers.extend(
                [
                    nn.Conv2d(inputs, outputs, (3, 5), stride=(1, stride), padding=(1, 2), bias=False),
                    nn.BatchNorm2d(outputs),
                    nn.ReLU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        self.attention = nn.Linear(32, 1)
        self.presence = nn.Linear(32, 1)
        self.distance = nn.Linear(32, 1)
        channels = [i for i in range(N_CHANNELS) if i not in NOISY_CHANNELS]
        self.register_buffer("metres", torch.tensor(channels) * (CABLE_LENGTH_M / (N_CHANNELS - 1)))

    def forward(self, windows):
        # Reduce frequency only. Each attention weight still corresponds to one physical channel.
        features = self.encoder(windows.unsqueeze(1)).mean(dim=-1).transpose(1, 2)
        weights = self.attention(features).squeeze(-1).softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * features).sum(dim=1)
        logits = self.presence(pooled).squeeze(-1)
        distance = self.distance(pooled).squeeze(-1).sigmoid() * THRESHOLD_M
        return logits, distance, weights @ self.metres, weights


def losses(logits, distance, target):
    near = target <= THRESHOLD_M
    presence = F.binary_cross_entropy_with_logits(logits, near.float(), reduction="sum")
    regression = F.huber_loss(distance[near] / THRESHOLD_M, target[near] / THRESHOLD_M, reduction="sum")
    return presence, regression, near


def train_epoch(model, loader, optimizer, device):
    model.train()
    for windows, target in loader:
        optimizer.zero_grad(set_to_none=True)
        logits, distance, _, _ = model(windows.to(device))
        presence, regression, near = losses(logits, distance, target.to(device))
        loss = presence / len(target) + regression / near.sum().clamp_min(1)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, loader, device, examples=None):
    model.eval()
    presence_sum = regression_sum = absolute_error = 0.0
    confusion = torch.zeros(4, dtype=torch.long, device=device)
    for windows, target in loader:
        target = target.to(device)
        logits, distance, position, weights = model(windows.to(device))
        presence, regression, near = losses(logits, distance, target)
        presence_sum += presence.item()
        regression_sum += regression.item()
        absolute_error += (distance[near] - target[near]).abs().sum().item()
        # Match the baseline's class order, near first and far second.
        confusion += torch.bincount(2 * (~near).long() + (logits < 0).long(), minlength=4)
        if examples is not None:
            valid = (position >= 0) & (position <= CABLE_LENGTH_M)
            if not valid.all() or not torch.allclose(weights.sum(1), torch.ones_like(position)):
                raise ValueError("Invalid attention or along-cable estimate")
            if not examples:
                examples.update(position_m=position[:4].tolist(), attention=weights[:4].tolist())
    count = int(confusion[:2].sum())
    loss = presence_sum / len(loader.dataset) + regression_sum / max(count, 1)
    if not np.isfinite(loss):
        raise ValueError("Non-finite evaluation loss")
    return loss, {
        "classification": {"confusion": confusion.reshape(2, 2).tolist()},
        "regression": {"absolute_error": absolute_error, "count": count},
    }


def save(path, value):
    temporary = path.with_suffix(".tmp")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    else:
        torch.save(value, temporary)
    temporary.replace(path)


def fit(dataset, fold, directory, device, identity):
    path = directory / f"fold-{fold.fold}.pt"
    result = path.with_suffix(".json")
    if result.exists():
        cached = json.loads(result.read_text())
        if cached["identity"] != identity or cached["day"] != fold.test_day:
            raise ValueError(f"Different run settings in {result}")
        return cached["scores"]

    torch.manual_seed(SEED + fold.fold)
    model = M1().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train = Windows(dataset, fold, fold.train_days)
    validation = DataLoader(Windows(dataset, fold, [fold.val_day]), batch_size=BATCH_SIZE)
    start, best_epoch, best_loss = 0, 0, float("inf")
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(f"Different run settings in {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_epoch, best_loss = state["epoch"], state["best_epoch"], state["best_loss"]
        best = state["best"]

    for epoch in range(start + 1, EPOCHS + 1):
        if epoch - 1 - best_epoch >= PATIENCE:
            break
        # Derive the shuffle from the epoch so an interrupted run resumes in the same order.
        generator = torch.Generator().manual_seed(SEED + fold.fold * EPOCHS + epoch)
        loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
        train_epoch(model, loader, optimizer, device)
        loss, _ = evaluate(model, validation, device)
        if loss < best_loss:
            best_epoch, best_loss = epoch, loss
            best = deepcopy(model.state_dict())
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
            },
        )
        print(f"Fold {fold.fold} epoch {epoch} validation loss {loss:.5f} best epoch {best_epoch}", flush=True)

    model.load_state_dict(best)
    test = DataLoader(Windows(dataset, fold, [fold.test_day]), batch_size=BATCH_SIZE)
    examples = {}
    _, scores = evaluate(model, test, device, examples)
    save(directory / f"attention-{fold.fold}.json", examples)
    scores.update(best_epoch=best_epoch, validation_loss=best_loss)
    save(result, {"identity": identity, "day": fold.test_day, "scores": scores})
    return scores


def run(dataset, directory, device):
    folds = dataset.folds()
    days = set(dataset.days)
    if (
        len(folds) != 10
        or len(days) != 10
        or {f.test_day for f in folds} != days
        or {f.fold for f in folds} != set(range(10))
    ):
        raise ValueError("Expected ten distinct held-out days")
    for fold in folds:
        split = [*fold.train_days, fold.val_day, fold.test_day]
        if len(split) != 10 or set(split) != days:
            raise ValueError(f"Overlapping or missing days in fold {fold.fold}")
    if bad := dataset.verify():
        raise ValueError(f"Failed dataset verification: {bad}")
    if dataset.manifest["channels_dropped"] != list(NOISY_CHANNELS):
        raise ValueError("Unexpected channel mapping")
    torch.backends.cudnn.deterministic = True
    runtime = {
        "Python": platform.python_version(),
        "PyTorch": str(torch.__version__),
        "NumPy": np.__version__,
        "pandas": pd.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "CUDA": torch.version.cuda,
    }
    identity = {
        "source_md5": dataset.manifest["source_md5"],
        "files": dataset.manifest["sha256"],
        "code": sha256(Path(__file__)),
        "folds": [asdict(fold) for fold in folds],
        "runtime": runtime,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "patience": PATIENCE,
        "lr": LEARNING_RATE,
    }
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "run.json"
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError("Run settings changed. Choose a new output directory.")
    save(metadata, identity)
    results = {fold.test_day: fit(dataset, fold, directory, device, identity) for fold in folds}
    save(directory / "summary.json", {"run": identity, "days": results})


def smoke(dataset, device):
    """Exercise training and validation without scoring any held-out data or saving checkpoints."""
    fold = dataset.folds()[0]
    torch.manual_seed(SEED)
    model = M1().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train = Windows(dataset, fold, fold.train_days)
    validation = Windows(dataset, fold, [fold.val_day])
    train_epoch(model, [next(iter(DataLoader(train, batch_size=BATCH_SIZE)))], optimizer, device)
    loader = DataLoader(torch.utils.data.Subset(validation, range(min(BATCH_SIZE, len(validation)))), BATCH_SIZE)
    examples = {}
    loss, _ = evaluate(model, loader, device, examples)
    print(f"Smoke check on {device} | validation loss {loss:.5f} | acoustic estimates (m) {examples['position_m']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=data_dir() / "m1" / "cnn")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab.")
    device = torch.device(args.device)
    dataset = ProcessedDataset()
    if args.smoke:
        smoke(dataset, device)
    else:
        run(dataset, args.output, device)


if __name__ == "__main__":
    main()
