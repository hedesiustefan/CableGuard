"""Export the ten paired, held-out M1 models and check ONNX predictions against PyTorch."""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from cableguard import registry
from cableguard.common.db import get_engine
from cableguard.etl.dataset import ProcessedDataset, data_dir, sha256
from cableguard.inference import bundle
from training.m1 import anomaly_report, autoencoder, cnn

RESULTS = Path("docs/results")


class Detector(nn.Module):
    def __init__(self, model, normalization):
        super().__init__()
        self.model = model
        mean, std = normalization
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, windows):
        logits, distance, position, attention = self.model((windows - self.mean) / self.std)
        return logits.sigmoid(), distance, position, attention


class Reconstruction(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, windows):
        return autoencoder.window_errors(self.model.squared_error(windows))


def export_network(model: nn.Module, path: Path, kind: str) -> None:
    example = torch.zeros(2, *bundle.SHAPE)
    torch.onnx.export(
        model.eval(),
        (example,),
        path,
        input_names=["windows"],
        output_names=bundle.OUTPUTS[kind],
        dynamo=True,
        dynamic_shapes={"windows": {0: torch.export.Dim("batch", min=1)}},
        external_data=False,
        opset_version=18,
    )
    onnx.checker.check_model(path)


def check_run(dataset, folds, directory, module):
    name = module.__name__.split(".")[-1]
    summary = json.loads((directory / "summary.json").read_text())
    if summary != json.loads((RESULTS / f"m1_{name}.json").read_text()):
        raise ValueError(f"{name} results differ from the published summary")
    run = summary["run"]
    # Parquet metadata varies between Colab and the laptop. The arrays and fold statistics must match exactly.
    files = {key: value for key, value in dataset.manifest["sha256"].items() if key != "windows.parquet"}
    if (
        run["source_md5"] != dataset.manifest["source_md5"]
        or run["code"] != sha256(Path(module.__file__))
        or run["folds"] != [asdict(f) for f in folds]
        or {key: value for key, value in run["files"].items() if key != "windows.parquet"} != files
        or summary["days"].keys() != set(dataset.days)
    ):
        raise ValueError(f"Different data, splits or training code for {name}")
    return summary


def checkpoint(directory, summary, fold):
    prefix = directory / f"fold-{fold.fold}"
    scores = summary["days"][fold.test_day]
    result = json.loads(prefix.with_suffix(".json").read_text())
    state = torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu")
    if (
        result != {"identity": summary["run"], "day": fold.test_day, "scores": scores}
        or state["identity"] != summary["run"]
        or state["best_epoch"] != scores["best_epoch"]
        or state["best_loss"] != scores["validation_loss"]
    ):
        raise ValueError(f"Checkpoint mismatch for {prefix}")
    return state


def check_parity(pair, detector, scorer, windows):
    actual = pair.predict(windows)
    with torch.inference_mode():
        expected = detector(torch.from_numpy(windows))
    for got, want in zip(
        (actual.vessel_prob, actual.distance_m, actual.position_m, actual.attention), expected, strict=True
    ):
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-4, atol=1e-5)
    scores = scorer.score(windows)
    np.testing.assert_allclose(actual.error, scores.error, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(actual.anomaly_score, scores.percentile / 100, atol=1 / len(scorer.reference))
    np.testing.assert_array_equal(actual.error > scorer.cutoff, scores.flagged)
    np.testing.assert_array_equal(actual.vessel_prob >= 0.5, expected[0].numpy() >= 0.5)


def export_fold(stage, dataset, fold, cnn_dir, ae_dir, cnn_summary, ae_summary):
    day = fold.test_day
    cnn_state = checkpoint(cnn_dir, cnn_summary, fold)
    ae_state = checkpoint(ae_dir, ae_summary, fold)
    model = cnn.M1()
    model.load_state_dict(cnn_state["best"])
    detector = Detector(model, dataset.normalization(fold)).eval()
    scorer = autoencoder.Scorer.load(ae_dir / f"scorer-{fold.fold}.pt")
    if not all(
        torch.equal(value, ae_state["best"][key]) for key, value in scorer.model.state_dict().items()
    ) or not np.array_equal(scorer.reference, np.sort(ae_state["reference"].numpy())):
        raise ValueError(f"Autoencoder scorer mismatch for {day}")
    cnn_file, ae_file = stage / f"{day}-cnn.onnx", stage / f"{day}-autoencoder.onnx"
    export_network(detector, cnn_file, "cnn")
    export_network(Reconstruction(scorer.model), ae_file, "autoencoder")
    np.save(stage / f"{day}-reference.npy", scorer.reference, allow_pickle=False)
    pair = bundle.Pair(bundle.session(cnn_file, "cnn"), bundle.session(ae_file, "autoencoder"), scorer.reference)
    shard = dataset.day(day)
    sample = shard[np.linspace(0, len(shard) - 1, min(64, len(shard)), dtype=int)]
    check_parity(pair, detector, scorer, sample)
    print(f"{day} verified {len(sample)} held-out windows", flush=True)


def export(dataset, version, cnn_dir, ae_dir, root=None):
    folds = autoencoder.check_dataset(dataset)
    cnn_summary = check_run(dataset, folds, cnn_dir, cnn)
    ae_summary = check_run(dataset, folds, ae_dir, autoencoder)
    anomaly_report.verify(dataset, ae_summary)
    card = {
        "source_md5": dataset.manifest["source_md5"],
        "data_hash": sha256(dataset.root / "manifest.json"),
        "folds": [asdict(f) for f in folds],
        "contract": bundle.CONTRACT,
        "metrics": {
            "cnn": cnn_summary["days"],
            "autoencoder": {
                day: {key: value for key, value in row.items() if key not in autoencoder.GROUPS}
                | {group: {k: row[group][k] for k in ("count", "flagged")} for group in autoencoder.GROUPS}
                for day, row in ae_summary["days"].items()
            },
        },
        "training": {
            name: {
                "run": summary["run"],
                "trained_at": datetime.fromtimestamp((directory / "summary.json").stat().st_mtime, UTC).isoformat(),
                "checkpoints": {f.test_day: sha256(directory / f"fold-{f.fold}.pt") for f in folds},
            }
            for name, summary, directory in [("cnn", cnn_summary, cnn_dir), ("autoencoder", ae_summary, ae_dir)]
        },
        "limitations": [
            "Acoustic position lacks geographic ground truth.",
            "Anomaly scores depend on the calibration day and do not establish anchor drag.",
            "Replay is restricted to the ten Marlinks-NS recording days.",
        ],
    }
    with registry.publish(bundle.NAME, version, card, root) as stage:
        for fold in folds:
            export_fold(stage, dataset, fold, cnn_dir, ae_dir, cnn_summary, ae_summary)
    return (root or registry.models_dir()) / bundle.NAME / version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, default=data_dir() / "m1" / "cnn")
    parser.add_argument("--autoencoder", type=Path, default=data_dir() / "m1" / "autoencoder")
    parser.add_argument("--version", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.activate and args.no_register:
        parser.error("--activate requires registration")
    if not (args.cnn / "summary.json").is_file():
        parser.error(f"Missing CNN checkpoints in {args.cnn}. See the Colab handoff in training/README.md.")
    path = export(ProcessedDataset(), args.version, args.cnn, args.autoencoder)
    print(path)
    if not args.no_register:
        engine = get_engine("owner")
        try:
            print("Registered model", registry.register(engine, path))
            if args.activate:
                registry.activate(engine, bundle.NAME, args.version)
        finally:
            engine.dispose()


if __name__ == "__main__":
    main()
