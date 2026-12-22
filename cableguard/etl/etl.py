"""Marlinks-NS HDF5 -> per-day float32 log-energy shards, windows.parquet, folds.json, norm/, manifest.json.

Usage:
    uv run python -m cableguard.etl.etl
    uv run python -m cableguard.etl.etl --h5 X.h5 --out DIR
    uv run python -m cableguard.etl.etl --verify

Output (see docs/dataset.md):
    days/<day>/X.npy     (windows, 247, 100) float32 log10 energy, channels 59-61 removed
    windows.parquet      one row per window: das_sample_idx, ts, day, row, distance_m, ship info
    folds.json           day-wise 10-fold split: test day, next day as validation, the rest for training
    norm/fold_<k>.npy    (2, 100): per-band mean and std of the fold's training days only
    manifest.json        day counts, source MD5, git commit and the SHA-256 of every file above

The output is built in <out>.tmp and only replaces <out> when the run succeeds.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from cableguard.common.constants import FEATURE_BANDS
from cableguard.etl.dataset import ProcessedDataset, data_dir, sha256
from cableguard.etl.download import FILES, H5_NAME

N_CHANNELS = 250
NOISY_CHANNELS = (59, 60, 61)
LOG_EPS = 1e-20
DEFAULT_CHUNK_ROWS = 1169
QUIET_DISTANCE_M = 3000.0


class ETLError(RuntimeError):
    pass


def read_index(f: h5py.File) -> pd.DataFrame:
    if f["X"].shape[1:] != (N_CHANNELS, FEATURE_BANDS):
        raise ETLError(f"X has shape {f['X'].shape}, expected (n, {N_CHANNELS}, {FEATURE_BANDS})")

    ts = pd.to_datetime(np.char.decode(f["datetimes"][:]), format="%Y-%m-%d %H:%M:%S%z", utc=True)
    if not ts.is_monotonic_increasing:
        raise ETLError("timestamps are not sorted")

    ship = f["ship_info"]
    lengths = {"X": f["X"].shape[0], "y": f["y"].shape[0], "datetimes": len(ts)}
    lengths |= {f"ship_info/{k}": ship[k].shape[0] for k in ("type", "length", "beam")}
    if len(set(lengths.values())) != 1:
        raise ETLError(f"datasets have different lengths: {lengths}")

    df = pd.DataFrame(
        {
            "das_sample_idx": np.arange(len(ts), dtype=np.int64),
            "ts": ts,
            "distance_m": f["y"][:].astype(np.float32),
            "ship_type": np.char.decode(ship["type"][:]),
            "ship_length_m": ship["length"][:].astype(np.float32),
            "ship_beam_m": ship["beam"][:].astype(np.float32),
        }
    )
    if df["distance_m"].isna().any() or (df["distance_m"] < 0).any():
        raise ETLError("distance labels contain NaN or negative values")

    df["day"] = df["ts"].dt.strftime("%Y-%m-%d")
    df["row"] = df.groupby("day").cumcount()
    return df


def make_folds(days: list[str]) -> list[dict]:
    folds = []
    for i, test_day in enumerate(days):
        val_day = days[(i + 1) % len(days)]
        train = [d for d in days if d not in (test_day, val_day)]
        folds.append({"fold": i, "test_day": test_day, "val_day": val_day, "train_days": train})
    return folds


def write_days(X: h5py.Dataset, index: pd.DataFrame, out_dir: Path, chunk_rows: int) -> dict[str, np.ndarray]:
    keep = [c for c in range(N_CHANNELS) if c not in NOISY_CHANNELS]
    bounds = {day: (int(rows[0]), int(rows[-1]) + 1) for day, rows in index.groupby("day").indices.items()}
    shards, sums = {}, {}
    alive = np.zeros(len(keep), dtype=bool)
    for day, (start, stop) in bounds.items():
        (out_dir / "days" / day).mkdir(parents=True, exist_ok=True)
        shards[day] = open_memmap(
            out_dir / "days" / day / "X.npy",
            mode="w+",
            dtype=np.float32,
            shape=(stop - start, len(keep), FEATURE_BANDS),
        )
        sums[day] = np.zeros((3, FEATURE_BANDS), dtype=np.float64)

    try:
        for i in range(0, X.shape[0], chunk_rows):
            block = X[i : i + chunk_rows]
            if not np.isfinite(block).all():
                raise ETLError(f"non-finite values in X[{i}:{i + len(block)}]")
            if (block < 0).any():
                raise ETLError(f"negative energies in X[{i}:{i + len(block)}]")
            alive |= (block[:, keep, :] > 0).any(axis=(0, 2))
            log = np.log10(block[:, keep, :] + LOG_EPS).astype(np.float32)
            for day, (start, stop) in bounds.items():
                lo, hi = max(start, i), min(stop, i + len(block))
                if lo >= hi:
                    continue
                part = log[lo - i : hi - i]
                shards[day][lo - start : hi - start] = part
                sums[day] += [
                    np.full(FEATURE_BANDS, part.shape[0] * part.shape[1]),
                    part.sum(axis=(0, 1), dtype=np.float64),
                    np.square(part, dtype=np.float64).sum(axis=(0, 1)),
                ]

        if not alive.all():
            raise ETLError(f"channels with only zero energy: {[keep[c] for c in np.flatnonzero(~alive)]}")
        for shard in shards.values():
            shard.flush()
    finally:
        # Close the day files even when the run fails: Windows cannot delete files that are still open.
        shards.clear()
    return sums


def fold_stats(sums: dict[str, np.ndarray], train_days: list[str]) -> tuple[np.ndarray, np.ndarray]:
    count, total, total_sq = np.sum([sums[d] for d in train_days], axis=0)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def git_commit() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "cableguard"], capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("-dirty" if dirty.stdout.strip() else "")


def run_etl(h5_path: Path, out_dir: Path, chunk_rows: int | None = None) -> dict:
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        manifest = _build(h5_path, tmp, chunk_rows)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    old = out_dir.with_name(out_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out_dir.exists():
        out_dir.rename(old)
    tmp.rename(out_dir)
    shutil.rmtree(old, ignore_errors=True)
    return manifest


def _build(h5_path: Path, out_dir: Path, chunk_rows: int | None) -> dict:
    with h5py.File(h5_path, "r") as f:
        index = read_index(f)
        rows = chunk_rows or (f["X"].chunks[0] if f["X"].chunks else DEFAULT_CHUNK_ROWS)
        sums = write_days(f["X"], index, out_dir, rows)

    index.to_parquet(out_dir / "windows.parquet", index=False)
    folds = make_folds(list(sums))
    (out_dir / "folds.json").write_text(json.dumps({"folds": folds}, indent=2) + "\n")

    (out_dir / "norm").mkdir()
    for fold in folds:
        np.save(out_dir / "norm" / f"fold_{fold['fold']}.npy", np.stack(fold_stats(sums, fold["train_days"])))

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    per_day = index.groupby("day")
    manifest = {
        "source": h5_path.name,
        "source_md5": FILES.get(h5_path.name),
        "git_commit": git_commit(),
        "channels_dropped": list(NOISY_CHANNELS),
        "values": f"log10(energy + {LOG_EPS})",
        "windows": len(index),
        "days": per_day.size().to_dict(),
        "windows_without_vessel_within_3km": per_day["distance_m"]
        .apply(lambda d: int((d > QUIET_DISTANCE_M).sum()))
        .to_dict(),
        "sha256": {p.relative_to(out_dir).as_posix(): sha256(p) for p in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", type=Path, default=data_dir() / "raw" / H5_NAME)
    ap.add_argument("--out", type=Path, default=data_dir() / "processed")
    ap.add_argument("--verify", action="store_true", help="only check the hashes of an existing output")
    args = ap.parse_args(argv)

    if args.verify:
        bad = ProcessedDataset(args.out).verify()
        for name in bad:
            print(f"[FAIL] {name}")
        print("all files match manifest.json" if not bad else f"{len(bad)} file(s) differ from manifest.json")
        return 1 if bad else 0

    manifest = run_etl(args.h5, args.out)
    for day, n in manifest["days"].items():
        print(f"  {day}: {n} windows")
    print(f"done: {manifest['windows']} windows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
