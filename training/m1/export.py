"""Train the CableGuard-protocol XGBoost on all ten days, export it with a card and register it."""

import argparse
from datetime import UTC, datetime

import numpy as np
import xgboost as xgb

from cableguard import registry
from cableguard.common.db import get_engine
from cableguard.etl.dataset import ProcessedDataset, sha256
from cableguard.etl.etl import git_commit
from training.m1.baseline import SETTINGS, VERSIONS, run_protocol
from training.m1.features import THRESHOLD_M, examples, load_features
from training.m1.report import metrics

NAME = "m1_xgb"
PROTOCOL = "cableguard"


def cv_metrics(folds: list) -> dict:
    results = run_protocol(PROTOCOL, folds)
    n, f1_weighted, f1_near, count, mae = metrics(list(results.values()))
    return {
        "protocol": f"{PROTOCOL}, day-wise 10-fold CV, pooled over held-out days",
        "windows": n,
        "f1_weighted": round(f1_weighted, 2),
        "f1_near": round(f1_near, 2),
        "mae_m": round(mae, 2),
        "mae_windows": count,
    }


def fit(arrays: dict[str, np.ndarray]) -> dict[str, xgb.XGBModel]:
    x, y, _ = examples(PROTOCOL, "classification", arrays)
    classifier = xgb.XGBClassifier(objective="binary:logistic", **SETTINGS).fit(x, y)
    x, y, _ = examples(PROTOCOL, "regression", arrays)
    regressor = xgb.XGBRegressor(objective="reg:squarederror", **SETTINGS).fit(x, y)
    return {"classifier": classifier, "regressor": regressor}


def card(dataset: ProcessedDataset, cv: dict) -> dict:
    return {
        "data_hash": sha256(dataset.root / "manifest.json"),
        "trained_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "training_days": dataset.days,
        "features": "mean over the 247 ETL channels of log10 energy, 100 bands, one 10 s window",
        "outputs": {
            "classifier": f"class 1 = no vessel within {THRESHOLD_M} m, class 0 = vessel within {THRESHOLD_M} m",
            "regressor": f"distance in m, trained on windows with a vessel within {THRESHOLD_M} m only",
        },
        "intended_use": (
            "Online M1 in CableGuard: flag a vessel within 1 km of the cable and estimate its distance, "
            "one 10 s window at a time, as input to fusion and M2. Not a safety system on its own."
        ),
        "limitations": [
            "Trained on 10 days (16-25 June 2023) of one cable section off Zeebrugge; other seasons, weather "
            "and cables are untested.",
            "Labels come from AIS, so vessels without AIS are missing from the training data.",
            "Detection is defined at 1 km only; the distance is meaningful only when the classifier says near.",
            "Single-window features (no context from neighbouring windows) and no along-cable position.",
            "Settings taken from the published baseline without tuning; CV metrics are pooled held-out days.",
        ],
        "settings": SETTINGS,
        "versions": VERSIONS,
        "metrics": cv,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--no-register", action="store_true", help="only write models/<name>/<version>/")
    args = parser.parse_args(argv)
    dataset = ProcessedDataset()
    cv = cv_metrics(dataset.folds())
    _, arrays = load_features(PROTOCOL)
    print("Training on all days", flush=True)
    path = registry.export(NAME, args.version, fit(arrays), card(dataset, cv))
    print(path)
    if args.no_register:
        return
    engine = get_engine("owner")
    try:
        model_id = registry.register(engine, path)
        print(f"registered {NAME} {args.version} (model_id {model_id})")
        if args.activate:
            registry.activate(engine, NAME, args.version)
            print("activated")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
