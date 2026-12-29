"""Check M1 preprocessing, held-out splits and pooled metrics on small inputs."""

import h5py
import numpy as np
import pytest

from cableguard.etl.dataset import Fold
from training.m1 import baseline
from training.m1.features import examples, raw_bands
from training.m1.report import metrics, render


def test_channel_averages_use_log_floor_and_all_channels(tmp_path):
    energy = np.full((7, 250, 2), 1e-14)
    energy[:, 59:62] = 0
    energy[:, :, 1] = 1e-24
    with h5py.File(tmp_path / "small.h5", "w") as source:
        x = source.create_dataset("X", data=energy, chunks=(3, 10, 2))
        actual = raw_bands(x)
    assert actual.shape == (7, 2)
    assert actual[:, 0] == pytest.approx((247 * np.log(1e-14) + 3 * np.log(1e-23)) / 250)
    assert actual[:, 1] == pytest.approx(np.log(1e-23))


def test_features_and_targets_follow_public_grouping():
    bands = np.arange(16).reshape(8, 2)
    data = {
        "bands": bands,
        "distance": np.array([1000, 1001, 200, 300, 1500, 400, 500, 600]),
        "days": np.array(["a"] * 3 + ["b"] * 5),
    }
    x, y, days = examples("published", "classification", data)
    assert x.shape == (4, 10)
    assert x[1].tolist() == list(range(2, 12))
    assert y.tolist() == [0, 0, 0, 0]
    assert days.tolist() == ["a", "a", "a", "b"]
    x, y, days = examples("published", "regression", data)
    assert x[0].tolist() == bands[[0, 2, 3, 5, 6]].ravel().tolist()
    assert y.tolist() == [300, 400]
    assert days.tolist() == ["a", "a"]
    assert examples("cableguard", "classification", data)[1].tolist() == [0, 1, 0, 0, 1, 0, 0, 0]
    assert examples("cableguard", "regression", data)[1].tolist() == [1000, 200, 300, 400, 500, 600]


def test_day_splits():
    fold = Fold(0, "a", "b", ["c"])
    days = np.repeat(["a", "b", "c"], 10)
    train, validation, test = baseline.split("cableguard", days, fold)
    assert set(days[train]) == {"c"} and set(days[validation]) == {"b"} and set(days[test]) == {"a"}
    train, validation, test = baseline.split("published", days, fold)
    assert (len(train), len(validation), len(test)) == (16, 4, 10)
    assert np.array_equal(np.sort(np.r_[train, validation, test]), np.arange(30))
    assert set(days[test]) == {"a"}


def test_smoothing_uses_five_consecutive_predictions():
    truth = np.array([0, 0, 1, 0, 1, 1])
    predictions = np.array([1, 1, 0, 1, 0, 0])
    assert baseline.score("published", "classification", truth, predictions)["confusion"] == [[0, 1], [1, 0]]
    regression = baseline.score("published", "regression", truth, predictions)
    assert regression == pytest.approx({"absolute_error": 0.4, "count": 2})
    assert baseline.score("cableguard", "regression", truth, predictions)["count"] == 6


def test_pooling_uses_support_and_combined_confusion_matrix():
    folds = [
        {"classification": {"confusion": [[2, 0], [0, 0]]}, "regression": {"absolute_error": 4, "count": 2}},
        {"classification": {"confusion": [[0, 1], [1, 6]]}, "regression": {"absolute_error": 16, "count": 1}},
    ]
    assert metrics(folds) == pytest.approx((10, 80, 100 * 2 / 3, 3, 20 / 3))
    with pytest.raises(ValueError, match="ten matching"):
        render({"published": {}, "cableguard": {}}, {})


def test_completed_folds_resume_and_changed_settings_invalidate_cache(tmp_path, monkeypatch):
    cache = tmp_path / "bands.npz"
    cache.write_bytes(b"fixture")
    arrays = {
        "bands": np.arange(30).reshape(15, 2),
        "distance": np.arange(15) * 100,
        "days": np.repeat(["a", "b", "c"], 5),
    }
    monkeypatch.setattr(baseline, "load_features", lambda _: (cache, arrays))
    monkeypatch.setitem(baseline.SETTINGS, "n_estimators", 2)
    folds = [Fold(0, "a", "b", ["c"])]
    results = baseline.run_protocol("cableguard", folds)
    assert results["a"]["regression"]["count"] == 5
    monkeypatch.setattr(baseline, "fit_fold", lambda *args: pytest.fail("retrained an existing fold"))
    assert baseline.run_protocol("cableguard", folds) == results
    original = baseline.checkpoint_dir(cache, "cableguard", folds)
    monkeypatch.setitem(baseline.SETTINGS, "n_estimators", 3)
    assert baseline.checkpoint_dir(cache, "cableguard", folds) != original
