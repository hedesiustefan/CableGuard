"""Quick sanity check of the Marlinks-NS HDF5 file: structure, a few slices, expected values.

Works on the local file after download, or directly on Zenodo over HTTP (reads only a few MB),
so mistakes show up in minutes instead of after the full 14.1 GB download.

Usage:
    uv run python -m cableguard.etl.probe --remote                 # read from Zenodo, no download
    uv run python -m cableguard.etl.probe data/raw/dataset_sensor_range_1440_1690_0.h5
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from cableguard.etl.download import BASE_URL, H5_NAME

# Expectations from the dataset README (Zenodo record 15611778, v1.0.0).
N_SAMPLES = 74_771
N_CHANNELS = 250
N_BANDS = 100
NOISY_CHANNELS = [59, 60, 61]
FIRST_DAY, LAST_DAY = "2023-06-16", "2023-06-25"
WINDOW_S = 10

_results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    _results.append((bool(ok), msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


@contextmanager
def open_h5(source: str):
    if source.startswith("http"):
        import fsspec  # only needed for the remote probe

        with fsspec.open(source, "rb", block_size=4 * 1024 * 1024) as raw, h5py.File(raw, "r") as f:
            yield f
    else:
        with h5py.File(source, "r") as f:
            yield f


def decode_times(raw: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime([v.decode() if isinstance(v, bytes) else str(v) for v in raw], utc=True)


def probe(source: str) -> bool:
    print(f"Source: {source}\n")
    with open_h5(source) as f:
        print("1. Structure")
        keys = set(f.keys())
        check({"X", "y", "datetimes", "ship_info"} <= keys, f"top-level keys {sorted(keys)}")
        X, y, dt = f["X"], f["y"], f["datetimes"]
        check(X.shape == (N_SAMPLES, N_CHANNELS, N_BANDS), f"X shape {X.shape}, dtype {X.dtype}")
        check(y.shape == (N_SAMPLES,), f"y shape {y.shape}, dtype {y.dtype}")
        check(dt.shape == (N_SAMPLES,), f"datetimes shape {dt.shape}, dtype {dt.dtype}")
        si = f["ship_info"]
        check({"type", "length", "beam"} <= set(si.keys()), f"ship_info keys {sorted(si.keys())}")
        for k in si:
            check(si[k].shape == (N_SAMPLES,), f"ship_info/{k} shape {si[k].shape}, dtype {si[k].dtype}")
        print(f"  [info] X storage: chunks={X.chunks}, compression={X.compression}")

        print("\n2. Timestamps")
        times = decode_times(dt[:360])
        last = decode_times(dt[-1:])[0]
        print(f"  [info] first {times[0]}, last {last}")
        check(str(times[0].date()) == FIRST_DAY, f"first timestamp on {FIRST_DAY}")
        check(str(last.date()) == LAST_DAY, f"last timestamp on {LAST_DAY}")
        steps = np.asarray((times[1:] - times[:-1]).total_seconds())
        check((steps > 0).all(), "first hour strictly increasing")
        check(np.median(steps) == WINDOW_S, f"median step {np.median(steps):.0f} s (expected {WINDOW_S} s)")

        print("\n3. Labels")
        y_h = y[:360]
        print(f"  [info] y first hour: min {y_h.min():.0f} m, median {np.median(y_h):.0f} m, max {y_h.max():.0f} m")
        check(np.isfinite(y_h).all() and (y_h >= 0).all(), "y finite and >= 0 (metres)")
        types = [v.decode() if isinstance(v, bytes) else str(v) for v in si["type"][:360]]
        print(f"  [info] vessel types in first hour: {sorted(set(types))}")
        print(f"  [info] length/beam of sample 0: {si['length'][0]:.0f} m / {si['beam'][0]:.0f} m")

        print("\n4. Features")
        t0 = time.monotonic()
        block = X[:36]  # 6 minutes
        elapsed = time.monotonic() - t0
        mb = block.nbytes / 1e6
        print(f"  [info] read 36 windows ({mb:.1f} MB) in {elapsed:.1f} s")
        check(np.isfinite(block).all(), "values finite")
        check((block >= 0).all(), "energies >= 0")
        check(np.all(block[:, NOISY_CHANNELS, :] == 0), f"noisy channels {NOISY_CHANNELS} are all zero")
        other = np.delete(block, NOISY_CHANNELS, axis=1)
        check((other > 0).mean() > 0.99, f"other channels non-zero ({100 * (other > 0).mean():.1f}%)")
        print(f"  [info] energy range: {other.min():.3e} .. {other.max():.3e}, median {np.median(other):.3e}")
        tail = X[-1]
        check(np.isfinite(tail).all() and np.all(tail[NOISY_CHANNELS] == 0), "last sample also valid")
        total_gb = N_SAMPLES * N_CHANNELS * N_BANDS * X.dtype.itemsize / 1e9
        print(f"  [info] full X is {total_gb:.1f} GB in memory as {X.dtype}: never load it all at once")

    failed = [m for ok, m in _results if not ok]
    print(f"\n{len(_results) - len(failed)}/{len(_results)} checks passed")
    for m in failed:
        print(f"  FAILED: {m}")
    return not failed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", nargs="?", type=Path, help="local HDF5 file")
    p.add_argument("--remote", action="store_true", help="read directly from Zenodo instead of a local file")
    args = p.parse_args(argv)
    if args.remote == bool(args.path):
        p.error("give either a local path or --remote")
    source = BASE_URL.format(name=H5_NAME) if args.remote else str(args.path)
    return 0 if probe(source) else 1


if __name__ == "__main__":
    sys.exit(main())
