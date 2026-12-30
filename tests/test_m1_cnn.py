"""Small CPU checks for M1, including recovery after an interrupted epoch."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from cableguard.etl.dataset import ProcessedDataset, sha256
from cableguard.etl.etl import make_folds
from cableguard.simulator.geometry import CABLE_LENGTH_M
from training.m1 import cnn
from training.m1.report import metrics, render


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "processed"
    days = [str(i) for i in range(10)]
    (root / "norm").mkdir(parents=True)
    windows = []
    for i, day in enumerate(days):
        shard = root / "days" / day / "X.npy"
        shard.parent.mkdir(parents=True)
        np.save(shard, np.full((2, 247, 100), i, dtype=np.float32))
        np.save(root / "norm" / f"fold_{i}.npy", np.stack([np.ones(100), np.full(100, 2)]))
        windows.extend([(day, 0, 1000), (day, 1, 1001)])
    pd.DataFrame(windows, columns=["day", "row", "distance_m"]).to_parquet(root / "windows.parquet")
    (root / "folds.json").write_text(json.dumps({"folds": make_folds(days)}))
    hashes = {str(path.relative_to(root)): sha256(path) for path in root.rglob("*") if path.is_file()}
    manifest = {"days": days, "channels_dropped": [59, 60, 61], "sha256": hashes, "source_md5": "fixture"}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return ProcessedDataset(root)


def test_one_window_per_row_and_fold_normalization(dataset):
    fold = dataset.folds()[0]
    train = cnn.Windows(dataset, fold, fold.train_days)
    assert len(train) == 16
    assert {row[0] for row in train.index} == set(fold.train_days)
    x, target = train[0]
    assert x.shape == (247, 100)
    assert np.all(x == 0.5)
    assert target == 1000
    assert np.all(dataset.day("2")[0] == 2)


def test_spatial_attention_receives_gradients_from_both_tasks():
    torch.manual_seed(42)
    model = cnn.M1()
    logits, distance, position, weights = model(torch.randn(2, 247, 100))
    assert torch.allclose(weights.sum(1), torch.ones(2))
    assert torch.all((distance >= 0) & (distance <= 1000))
    assert torch.all((position >= 0) & (position <= CABLE_LENGTH_M))
    assert model.metres[[0, 58, 59, -1]].tolist() == pytest.approx(
        [0, CABLE_LENGTH_M * 58 / 249, CABLE_LENGTH_M * 62 / 249, CABLE_LENGTH_M]
    )
    presence, regression, near = cnn.losses(logits, distance, torch.tensor([1000.0, 1001.0]))
    assert near.tolist() == [True, False]
    for loss in (presence, regression):
        gradient = torch.autograd.grad(loss, model.attention.weight, retain_graph=True)[0]
        assert gradient.abs().sum() > 0
    _, far_loss, _ = cnn.losses(logits, distance, torch.full((2,), 3000.0))
    assert far_loss.item() == 0
    assert torch.autograd.grad(far_loss, model.distance.weight)[0].abs().sum() == 0


def test_resume_and_report(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(cnn, "EPOCHS", 2)
    device = torch.device("cpu")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    cnn.run(dataset, full, device)
    train = cnn.train_epoch

    def interrupt(*args):
        if (resumed / "fold-0.pt").exists():
            raise InterruptedError
        train(*args)

    monkeypatch.setattr(cnn, "train_epoch", interrupt)
    with pytest.raises(InterruptedError):
        cnn.run(dataset, resumed, device)
    monkeypatch.setattr(cnn, "train_epoch", train)
    cnn.run(dataset, resumed, device)
    summary = json.loads((resumed / "summary.json").read_text())
    assert summary == json.loads((full / "summary.json").read_text())
    days = summary["days"]
    assert metrics(list(days.values()))[::3] == (20, 10)
    baseline = {"published": days, "cableguard": days}
    assert "| M1 CNN | 20 |" in render(baseline, {}, summary)
    with pytest.raises(ValueError, match="ten test days"):
        render(baseline, {}, {**summary, "days": {"0": days["0"]}})
    monkeypatch.setattr(cnn, "train_epoch", lambda *args: pytest.fail("Retrained a completed fold"))
    cnn.run(dataset, resumed, device)
    monkeypatch.setattr(cnn, "SEED", 43)
    with pytest.raises(ValueError, match="settings changed"):
        cnn.run(dataset, resumed, device)
