from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STD_FLOOR = 1e-6


def data_dir() -> Path:
    return Path(os.getenv("CABLEGUARD_DATA_DIR", "data")).expanduser()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Fold:
    fold: int
    test_day: str
    val_day: str
    train_days: list[str]


class ProcessedDataset:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else data_dir() / "processed"
        if not (self.root / "manifest.json").exists():
            raise FileNotFoundError(f"no processed dataset in {self.root}; run `make etl`")
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.days = list(self.manifest["days"])
        self.windows = pd.read_parquet(self.root / "windows.parquet")

    def folds(self) -> list[Fold]:
        return [Fold(**f) for f in json.loads((self.root / "folds.json").read_text())["folds"]]

    def day(self, day: str) -> np.ndarray:
        return np.load(self.root / "days" / day / "X.npy", mmap_mode="r")

    def load(self, days: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        days = sorted(days)
        X = np.concatenate([self.day(d) for d in days])
        meta = self.windows[self.windows["day"].isin(days)].sort_values("das_sample_idx").reset_index(drop=True)
        return X, meta["distance_m"].to_numpy(), meta

    def normalization(self, fold: Fold | int) -> tuple[np.ndarray, np.ndarray]:
        k = fold.fold if isinstance(fold, Fold) else fold
        mean, std = np.load(self.root / "norm" / f"fold_{k}.npy")
        return mean, np.maximum(std, STD_FLOOR)

    def verify(self) -> list[str]:
        bad = []
        for name, expected in self.manifest["sha256"].items():
            path = self.root / name
            if not path.is_file():
                bad.append(f"{name} (missing)")
                continue
            if sha256(path) != expected:
                bad.append(name)
        return bad
