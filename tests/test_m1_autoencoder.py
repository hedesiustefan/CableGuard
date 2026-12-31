"""Exercise background selection, calibration and recovery with a small ten-day dataset."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from cableguard.etl.dataset import ProcessedDataset, sha256
from cableguard.etl.etl import fold_stats, make_folds
from training.m1 import anomaly_report
from training.m1 import autoencoder as ae


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "processed"
    days = [str(i) for i in range(10)]
    rows = []
    for i, day in enumerate(days):
        shard = root / "days" / day / "X.npy"
        shard.parent.mkdir(parents=True)
        values = np.full((2, 247, 100), i, dtype=np.float32)
        values[1] = 1000
        np.save(shard, values)
        rows.extend([(day, 0, 3001), (day, 1, 3000)])
    pd.DataFrame(rows, columns=["day", "row", "distance_m"]).to_parquet(root / "windows.parquet")
    (root / "folds.json").write_text(json.dumps({"folds": make_folds(days)}))
    hashes = {str(path.relative_to(root)): sha256(path) for path in root.rglob("*") if path.is_file()}
    manifest = {"days": days, "channels_dropped": [59, 60, 61], "sha256": hashes, "source_md5": "fixture"}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return ProcessedDataset(root)


def test_statistics_use_only_training_background(dataset):
    fold = dataset.folds()[0]
    train = ae.Windows(dataset, fold.train_days, background_only=True)
    assert len(train) == 8
    assert {row[0] for row in train.index} == set(fold.train_days)
    assert all(row[2] == 3001 for row in train.index)
    sums = {day: ae.background_stats(dataset, day) for day in dataset.days}
    mean, std = fold_stats(sums, fold.train_days)
    assert np.allclose(mean, np.mean(range(2, 10)))
    assert np.allclose(std, np.std(range(2, 10)))


def test_reconstruction_and_localized_errors():
    model = ae.Autoencoder(np.zeros(100), np.ones(100))
    windows = torch.zeros(2, 247, 100)
    assert model(windows).shape == windows.shape
    windows[0, 120:125] = 4
    windows[1, :20] = 2
    assert ae.window_errors(windows.square()).tolist() == pytest.approx([5 * 16 / 13, 4])


def test_threshold_ties_and_percentiles():
    model = ae.Autoencoder(np.zeros(100), np.ones(100))
    scorer = ae.Scorer(model, np.arange(101))
    assert scorer.cutoff == 99
    scores = scorer.calibrate(np.array([0, 99, 100]))
    assert scores.flagged.tolist() == [False, False, True]
    assert scores.percentile.tolist() == pytest.approx([100 / 101, 10000 / 101, 100])
    with pytest.raises(ValueError, match="247"):
        scorer.score(np.zeros((250, 100)))


def test_resume_and_report(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "EPOCHS", 2)
    device = torch.device("cpu")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        expected = ae.run(dataset, full, device)
        train = ae.train_epoch

        def interrupt(*args):
            if (resumed / "fold-0.pt").exists():
                raise InterruptedError
            train(*args)

        monkeypatch.setattr(ae, "train_epoch", interrupt)
        with pytest.raises(InterruptedError):
            ae.run(dataset, resumed, device)
        monkeypatch.setattr(ae, "train_epoch", train)
        summary = ae.run(dataset, resumed, device)
        assert summary == expected
        monkeypatch.setattr(ae, "train_epoch", lambda *args: pytest.fail("Retrained a completed fold"))
        assert ae.run(dataset, resumed, device) == summary
        scorer = ae.Scorer.load(resumed / "scorer-0.pt")
        assert scorer.cutoff == summary["days"]["0"]["cutoff"]
        assert scorer.score(dataset.day("0")[0]).error.shape == (1,)
        assert np.allclose(scorer.model.mean.numpy(), 5.5)
    finally:
        torch.set_num_threads(threads)
    anomaly_report.report(dataset, summary, resumed)
    assert (resumed / "anomaly.png").is_file()
    assert json.loads((resumed / "summary.json").read_text()) == summary
    totals = anomaly_report.pooled(summary["days"])
    assert totals["background"]["count"] == totals["vessel"]["count"] == 10
    assert totals["vessel"]["flagged"] == 10
    with pytest.raises(ValueError, match="ten matching"):
        anomaly_report.verify(dataset, {**summary, "days": {}})
    summary["days"]["0"]["background"]["histogram"][0] += 1
    with pytest.raises(ValueError, match="Invalid background counts"):
        anomaly_report.verify(dataset, summary)
    monkeypatch.setattr(ae, "SEED", 43)
    with pytest.raises(ValueError, match="settings changed"):
        ae.run(dataset, resumed, device)


def test_corrupt_shard_stops_before_training(dataset, tmp_path):
    (dataset.root / "days/0/X.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="days/0/X.npy"):
        ae.run(dataset, tmp_path / "out", torch.device("cpu"))
    assert not (tmp_path / "out").exists()


def test_download_cell_runs_alone(monkeypatch):
    notebook = json.loads(Path("training/m1/autoencoder.ipynb").read_text())
    for cell in notebook["cells"][1:]:
        compile("".join(cell["source"]), cell["id"], "exec")
    drive, files = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive, files=files))
    monkeypatch.setattr(Path, "is_dir", lambda path: False)
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    exec("".join(notebook["cells"][-1]["source"]), {})
    drive.mount.assert_called_once_with("/content/drive")
    folder = "/content/drive/MyDrive/CableGuard/m1-autoencoder"
    assert [call.args[0] for call in files.download.call_args_list] == [
        f"{folder}/summary.json",
        f"{folder}/anomaly.png",
    ]
