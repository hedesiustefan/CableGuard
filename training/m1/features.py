"""Build compact band features for the public XGBoost and CableGuard protocols."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from cableguard.etl.dataset import ProcessedDataset, data_dir, sha256
from cableguard.etl.download import FILES, H5_NAME, md5sum
from cableguard.etl.etl import read_index
from cableguard.inference import features as shared
from cableguard.inference.features import channel_mean

THRESHOLD_M = 1000
WINDOW = 5


def raw_bands(x: h5py.Dataset) -> np.ndarray:
    """Keep all 250 channels and reduce each HDF5 block before reading the next."""
    bands = np.empty((x.shape[0], x.shape[2]), dtype=np.float64)
    step = x.chunks[0]
    for start in range(0, len(x), step):
        block = x[start : start + step]
        np.maximum(block, 1e-23, out=block)
        np.log(block, out=block)
        bands[start : start + len(block)] = block.mean(axis=1)
        del block
    return bands


def _published(path: Path) -> dict[str, np.ndarray]:
    if md5sum(path) != FILES[H5_NAME]:
        raise ValueError(f"checksum mismatch for {path}")
    with h5py.File(path) as source:
        index = read_index(source)
        return {
            "bands": raw_bands(source["X"]),
            "distance": source["y"][:],
            "days": index.day.to_numpy(dtype=str),
        }


def _cableguard(dataset: ProcessedDataset) -> dict[str, np.ndarray]:
    if bad := dataset.verify():
        raise ValueError(f"invalid processed dataset: {bad}")
    windows = dataset.windows
    bands = np.empty((len(windows), 100), dtype=np.float32)
    for day, rows in windows.groupby("day"):
        means = channel_mean(dataset.day(day))
        bands[rows.index] = means[rows.row.to_numpy()]
    return {"bands": bands, "distance": windows.distance_m.to_numpy(), "days": windows.day.to_numpy(dtype=str)}


def load_features(protocol: str) -> tuple[Path, dict[str, np.ndarray]]:
    """Reuse reduced data only for the same source files and feature implementation."""
    root = data_dir()
    if protocol == "published":
        source = root / "raw" / H5_NAME
        files = [source]
    elif protocol == "cableguard":
        dataset = ProcessedDataset()
        files = [dataset.root / "manifest.json", *(dataset.root / name for name in dataset.manifest["sha256"])]
    else:
        raise ValueError(f"unknown protocol {protocol}")
    inputs = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in files]
    identity = [sha256(Path(__file__)), sha256(Path(shared.__file__)), np.__version__, inputs]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    cache = root / "m1" / f"{protocol}-{key}.npz"
    if not cache.exists():
        print(f"Preparing {protocol} band features", flush=True)
        arrays = _published(source) if protocol == "published" else _cableguard(dataset)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(cache)
    with np.load(cache, allow_pickle=False) as data:
        return cache, dict(data)


def groups(values: np.ndarray) -> np.ndarray:
    """Five successive readings at stride one. The window axis comes last."""
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0)


def examples(protocol: str, task: str, arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bands, distances, days = arrays["bands"], arrays["distance"], arrays["days"]
    if task == "regression":
        near = distances <= THRESHOLD_M
        bands, targets, days = bands[near], distances[near], days[near]
    else:
        targets = (distances > THRESHOLD_M).astype(np.int32)
    if protocol == "cableguard":
        return bands, targets, days

    # The public runner groups the entire ordered sequence before splitting on the first day.
    features = groups(bands).transpose(0, 2, 1).reshape(-1, WINDOW * bands.shape[1])
    target_groups = groups(targets)
    if task == "classification":
        targets = (target_groups.sum(axis=1) > WINDOW // 2).astype(np.int32)
    else:
        targets = target_groups[:, WINDOW // 2]
    return features, targets, days[: len(targets)]
