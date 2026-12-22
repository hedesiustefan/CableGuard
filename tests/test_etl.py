import json

import h5py
import numpy as np
import pandas as pd
import pytest

from cableguard.etl.dataset import STD_FLOOR, ProcessedDataset
from cableguard.etl.download import FILES, H5_NAME
from cableguard.etl.etl import LOG_EPS, ETLError, main, make_folds, run_etl

DAYS = ["2023-06-16", "2023-06-17", "2023-06-18"]
PER_DAY = 13
KEEP = [c for c in range(250) if c not in (59, 60, 61)]


def _make_h5(path, shuffle=False, nonfinite=False, negative=False, dead_channel=False, short_y=False, chunks=None):
    ts = [
        (pd.Timestamp(f"{d} 00:00:08", tz="UTC") + pd.Timedelta(seconds=10 * i)).isoformat(sep=" ")
        for d in DAYS
        for i in range(PER_DAY)
    ]
    if shuffle:
        ts[0], ts[1] = ts[1], ts[0]
    n = len(ts)
    rng = np.random.default_rng(0)
    X = rng.uniform(1e-16, 1e-8, size=(n, 250, 100)) * np.repeat(np.arange(1, len(DAYS) + 1), PER_DAY)[:, None, None]
    X[:, 59:62, :] = 0.0
    if nonfinite:
        X[3, 5, 5] = np.nan
    if negative:
        X[3, 5, 5] = -1.0
    if dead_channel:
        X[:, 10, :] = 0.0
    y = np.linspace(50, 4000, n)
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=X, chunks=chunks)
        f["y"] = y[:-1] if short_y else y
        f["datetimes"] = np.array(ts, dtype="S26")
        g = f.create_group("ship_info")
        g["type"] = np.array([b"Cargo"] * n, dtype="S50")
        g["length"] = np.full(n, 120, dtype=np.float32)
        g["beam"] = np.full(n, 20, dtype=np.float32)
    return X, y


@pytest.fixture
def processed(tmp_path):
    X, y = _make_h5(tmp_path / "src.h5")
    out = tmp_path / "processed"
    manifest = run_etl(tmp_path / "src.h5", out, chunk_rows=8)
    return out, manifest, X, y


def test_shards_are_log_energy_per_day(processed):
    out, manifest, X, _ = processed
    assert manifest["days"] == {d: PER_DAY for d in DAYS}
    for i, day in enumerate(DAYS):
        arr = np.load(out / "days" / day / "X.npy")
        assert arr.dtype == np.float32
        assert arr.shape == (PER_DAY, 247, 100)
        expected = np.log10(X[i * PER_DAY : (i + 1) * PER_DAY][:, KEEP, :] + LOG_EPS)
        np.testing.assert_allclose(arr, expected, rtol=1e-6)


def test_windows_index(processed):
    out, _, _, y = processed
    w = pd.read_parquet(out / "windows.parquet")
    assert w["das_sample_idx"].tolist() == list(range(len(y)))
    assert str(w["ts"].dt.tz) == "UTC"
    np.testing.assert_allclose(w["distance_m"], y, rtol=1e-6)
    assert (w.groupby("day")["row"].apply(list) == [list(range(PER_DAY))] * len(DAYS)).all()


def test_folds_have_no_leakage():
    folds = make_folds([f"2023-06-{d}" for d in range(16, 26)])
    assert len(folds) == 10
    assert sorted(f["test_day"] for f in folds) == [f"2023-06-{d}" for d in range(16, 26)]
    for f in folds:
        assert f["test_day"] != f["val_day"]
        assert f["test_day"] not in f["train_days"] and f["val_day"] not in f["train_days"]
        assert len(f["train_days"]) == 8


def test_normalization_uses_training_days_only(processed):
    out, _, _, _ = processed
    ds = ProcessedDataset(out)
    everything = np.concatenate([ds.day(d) for d in DAYS]).astype(np.float64)
    for fold in ds.folds():
        train = np.concatenate([ds.day(d) for d in fold.train_days]).astype(np.float64)
        mean, std = ds.normalization(fold)
        assert mean.shape == std.shape == (100,)
        np.testing.assert_allclose(mean, train.mean(axis=(0, 1)), rtol=1e-5)
        np.testing.assert_allclose(std, train.std(axis=(0, 1)), rtol=1e-4)
        assert not np.allclose(mean, everything.mean(axis=(0, 1)), rtol=1e-3)


def test_rerun_gives_identical_outputs(tmp_path):
    _make_h5(tmp_path / "src.h5")
    first = run_etl(tmp_path / "src.h5", tmp_path / "a", chunk_rows=8)
    second = run_etl(tmp_path / "src.h5", tmp_path / "b", chunk_rows=5)
    assert first["sha256"] == second["sha256"]
    assert {"windows.parquet", "folds.json", "norm/fold_0.npy", f"days/{DAYS[0]}/X.npy"} <= set(first["sha256"])
    assert (tmp_path / "a" / "manifest.json").read_text() == (tmp_path / "b" / "manifest.json").read_text()


def test_reads_hdf5_chunks_by_default(tmp_path):
    X, _ = _make_h5(tmp_path / "src.h5", chunks=(7, 250, 100))
    run_etl(tmp_path / "src.h5", tmp_path / "out")
    arr = np.load(tmp_path / "out" / "days" / DAYS[1] / "X.npy")
    np.testing.assert_allclose(arr, np.log10(X[PER_DAY : 2 * PER_DAY][:, KEEP, :] + LOG_EPS), rtol=1e-6)


def test_counts_windows_without_vessel_within_3km(processed):
    out, manifest, _, y = processed
    days = np.repeat(DAYS, PER_DAY)
    assert manifest["windows_without_vessel_within_3km"] == {d: int((y[days == d] > 3000).sum()) for d in DAYS}
    assert json.loads((out / "manifest.json").read_text()) == manifest


def test_dataset_loader(processed):
    out, _, X, y = processed
    ds = ProcessedDataset(out)
    assert ds.days == DAYS
    fold = ds.folds()[0]
    X_te, y_te, meta = ds.load([fold.test_day])
    assert X_te.shape == (PER_DAY, 247, 100)
    np.testing.assert_allclose(y_te, y[:PER_DAY], rtol=1e-6)
    assert meta["das_sample_idx"].tolist() == list(range(PER_DAY))
    X_tr, y_tr, _ = ds.load(fold.train_days)
    assert len(X_tr) == len(y_tr) == PER_DAY * len(fold.train_days)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"nonfinite": True}, "non-finite"),
        ({"negative": True}, "negative"),
        ({"shuffle": True}, "not sorted"),
        ({"dead_channel": True}, r"only zero energy: \[10\]"),
        ({"short_y": True}, "different lengths"),
    ],
)
def test_rejects_bad_input(tmp_path, kwargs, match):
    _make_h5(tmp_path / "src.h5", **kwargs)
    with pytest.raises(ETLError, match=match):
        run_etl(tmp_path / "src.h5", tmp_path / "out")


def test_failed_rerun_keeps_the_previous_output(tmp_path):
    _make_h5(tmp_path / "good.h5")
    out = tmp_path / "processed"
    run_etl(tmp_path / "good.h5", out, chunk_rows=8)
    before = (out / "manifest.json").read_text()

    _make_h5(tmp_path / "bad.h5", nonfinite=True)
    with pytest.raises(ETLError):
        run_etl(tmp_path / "bad.h5", out, chunk_rows=8)

    assert (out / "manifest.json").read_text() == before
    assert ProcessedDataset(out).verify() == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.h5", "good.h5", "processed"]


def test_verify_finds_changed_and_missing_files(processed, capsys):
    out, _, _, _ = processed
    assert ProcessedDataset(out).verify() == []
    assert main(["--out", str(out), "--verify"]) == 0

    with (out / "days" / DAYS[1] / "X.npy").open("r+b") as f:
        f.seek(-4, 2)
        f.write(b"\x00\x00\x00\x00")
    (out / "norm" / "fold_2.npy").unlink()

    assert ProcessedDataset(out).verify() == [f"days/{DAYS[1]}/X.npy", "norm/fold_2.npy (missing)"]
    assert main(["--out", str(out), "--verify"]) == 1
    assert "2 file(s) differ" in capsys.readouterr().out


def test_manifest_records_lineage(tmp_path):
    _make_h5(tmp_path / H5_NAME)
    manifest = run_etl(tmp_path / H5_NAME, tmp_path / "out", chunk_rows=8)
    assert manifest["source"] == H5_NAME
    assert manifest["source_md5"] == FILES[H5_NAME]
    assert manifest["windows"] == PER_DAY * len(DAYS)
    assert "git_commit" in manifest


def test_std_has_a_floor(processed):
    out, _, _, _ = processed
    np.save(out / "norm" / "fold_0.npy", np.stack([np.zeros(100), np.zeros(100)]).astype(np.float32))
    _, std = ProcessedDataset(out).normalization(0)
    assert (std == np.float32(STD_FLOOR)).all()
