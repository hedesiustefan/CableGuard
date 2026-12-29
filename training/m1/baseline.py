"""Reproduce the published XGBoost experiments and the CableGuard day-wise baseline."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import xgboost as xgb
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from cableguard.etl.dataset import Fold, ProcessedDataset, sha256
from training.m1.features import WINDOW, examples, groups, load_features

PROTOCOLS = ("published", "cableguard")
TASKS = ("classification", "regression")
SETTINGS = {
    "booster": "gbtree",
    "learning_rate": 0.05,
    "max_depth": 10,
    "n_estimators": 500,
    "random_state": 42,
    "n_jobs": 4,
    "device": "cpu",
}
VERSIONS = {
    "Python": platform.python_version(),
    "XGBoost": xgb.__version__,
    "scikit-learn": sklearn.__version__,
    "NumPy": np.__version__,
}


def split(protocol: str, days: np.ndarray, fold: Fold) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    test = np.flatnonzero(days == fold.test_day)
    if protocol == "published":
        pool = np.flatnonzero(days != fold.test_day)
        train, validation = train_test_split(pool, test_size=0.2, random_state=SETTINGS["random_state"])
    else:
        train = np.flatnonzero(np.isin(days, fold.train_days))
        validation = np.flatnonzero(days == fold.val_day)
    return train, validation, test


def score(protocol: str, task: str, truth: np.ndarray, predicted: np.ndarray) -> dict:
    if protocol == "published":
        truth, predicted = groups(truth), groups(predicted)
        if task == "classification":
            truth = truth.sum(axis=1) > WINDOW // 2
            predicted = predicted.sum(axis=1) > WINDOW // 2
        else:
            truth, predicted = truth.mean(axis=1), predicted.mean(axis=1)
    if task == "classification":
        return {"confusion": confusion_matrix(truth, predicted, labels=[0, 1]).tolist()}
    return {"absolute_error": float(np.abs(truth - predicted).sum(dtype=np.float64)), "count": len(truth)}


def fit_fold(protocol: str, task: str, data: tuple, fold: Fold) -> dict:
    features, targets, days = data
    train, validation, test = split(protocol, days, fold)
    if not len(train) or not len(validation) or not len(test):
        raise ValueError(f"{task} fold {fold.fold} has an empty split")
    if task == "classification":
        model = xgb.XGBClassifier(objective="binary:logistic", **SETTINGS)
    else:
        model = xgb.XGBRegressor(objective="reg:squarederror", **SETTINGS)
    model.fit(features[train], targets[train], eval_set=[(features[validation], targets[validation])], verbose=False)
    predicted = model.predict(features[test])
    return score(protocol, task, targets[test], predicted)


def checkpoint_dir(cache: Path, protocol: str, folds: list[Fold]) -> Path:
    """Keep incompatible results apart, including changes to the feature data or fold assignments."""
    identity = [protocol, sha256(cache), sha256(Path(__file__)), SETTINGS, VERSIONS, [vars(fold) for fold in folds]]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache.parent / f"{protocol}-{key}"


def run_protocol(protocol: str, folds: list[Fold], selected: int | None = None) -> dict:
    cache, arrays = load_features(protocol)
    directory = checkpoint_dir(cache, protocol, folds)
    directory.mkdir(exist_ok=True)
    results = {}
    for task in TASKS:
        data = examples(protocol, task, arrays)
        for fold in folds:
            if selected is not None and fold.fold != selected:
                continue
            path = directory / f"{task}-{fold.fold}.json"
            if path.exists():
                result = json.loads(path.read_text())
                print(f"Resuming {protocol} {task} {fold.test_day}", flush=True)
            else:
                print(f"Training {protocol} {task} {fold.test_day}", flush=True)
                started = time.monotonic()
                result = fit_fold(protocol, task, data, fold)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(result, allow_nan=False))
                temporary.replace(path)
                print(f"Finished in {time.monotonic() - started:.1f} s: {result}", flush=True)
            results.setdefault(fold.test_day, {})[task] = result
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--fold", type=int, choices=range(10), help="run a single fold for a timing check")
    args = parser.parse_args()
    folds = ProcessedDataset().folds()
    if len(folds) != 10 or len({fold.test_day for fold in folds}) != 10:
        raise ValueError("expected ten distinct held-out days")
    for protocol in (args.protocol,) if args.protocol else PROTOCOLS:
        run_protocol(protocol, folds, args.fold)


if __name__ == "__main__":
    main()
