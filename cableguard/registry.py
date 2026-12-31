"""Exported model versions on disk and their rows in model_registry.

python -m cableguard.registry list [name]
python -m cableguard.registry activate <name> <version>
"""

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import sqlalchemy as sa
import xgboost as xgb
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors

from cableguard.common.constants import FEATURE_BANDS
from cableguard.common.db import ModelRegistry, get_engine
from cableguard.etl.dataset import sha256
from cableguard.inference import bundle

CARD = "card.json"
LOADERS = {"xgb_classifier": xgb.XGBClassifier, "xgb_regressor": xgb.XGBRegressor}


def models_dir() -> Path:
    return Path(os.getenv("CABLEGUARD_MODELS_DIR", "models"))


@dataclass(frozen=True)
class Loaded:
    model_id: int
    name: str
    version: str
    card: dict[str, Any]
    models: dict[str, Any]


def _component(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"Invalid model path component {value!r}")
    return value


def _artifact(file: Path) -> dict:
    kinds = {".json": f"xgb_{file.stem}", ".onnx": "onnx", ".npy": "calibration"}
    return {"file": file.name, "kind": kinds[file.suffix], "sha256": sha256(file)}


@contextmanager
def publish(name: str, version: str, card: dict, root: Path | None = None) -> Iterator[Path]:
    """Stage a whole version, validate it and publish it with one rename."""
    root = root or models_dir()
    target = root / _component(name) / _component(version)
    if target.exists():
        raise FileExistsError(f"{target} already exists; use a new version")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / version
        staged.mkdir()
        yield staged
        full = {**card, "name": name, "version": version, "exported_at": datetime.now(UTC).isoformat()}
        full["artifacts"] = {file.stem: _artifact(file) for file in staged.iterdir()}
        (staged / CARD).write_text(json.dumps(full, indent=2, sort_keys=True, allow_nan=False) + "\n")
        load_dir(staged)
        staged.rename(target)


def export(name: str, version: str, models: dict[str, Any], card: dict[str, Any], root: Path | None = None) -> Path:
    with publish(name, version, card, root) as staged:
        for role, model in models.items():
            if type(model) not in LOADERS.values():
                raise TypeError(f"no export format for {type(model).__name__}")
            if type(model) is not LOADERS.get(f"xgb_{role}"):
                raise ValueError(f"Wrong model for {role}")
            model.save_model(staged / f"{role}.json")
    return (root or models_dir()) / name / version


def read_card(path: Path) -> dict[str, Any]:
    return json.loads((path / CARD).read_text())


def verify(path: Path, card: dict | None = None) -> list[str]:
    if not (path / CARD).exists():
        return [str(path / CARD)]
    bad = []
    if card is None:
        card = read_card(path)
    for spec in card["artifacts"].values():
        file = path / _component(spec["file"])
        if file.is_symlink() or not file.is_file() or sha256(file) != spec["sha256"]:
            bad.append(str(file))
    return bad


def _load_xgb(path: Path, card: dict) -> dict:
    if card["artifacts"].keys() != {"classifier", "regressor"}:
        raise ValueError("Expected both classifier and regressor")
    models = {}
    for role, spec in card["artifacts"].items():
        if spec["kind"] != f"xgb_{role}" or spec["file"] != f"{role}.json":
            raise ValueError(f"Invalid {role} artifact")
        model = LOADERS[spec["kind"]]()
        model.load_model(path / spec["file"])
        models[role] = model
    classifier, regressor = models["classifier"], models["regressor"]
    width = classifier.n_features_in_
    if (
        width != regressor.n_features_in_
        or (card["name"] == "m1_xgb" and width != FEATURE_BANDS)
        or not np.array_equal(classifier.classes_, [0, 1])
        or classifier.objective != "binary:logistic"
        or regressor.objective != "reg:squarederror"
    ):
        raise ValueError("Incompatible XGBoost models")
    sample = np.zeros((2, width), dtype=np.float32)
    prob, distance = classifier.predict_proba(sample), regressor.predict(sample)
    if (
        prob.shape != (2, 2)
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
        or not np.allclose(prob.sum(axis=1), 1)
        or distance.shape != (2,)
        or not np.isfinite(distance).all()
    ):
        raise ValueError("Invalid XGBoost prediction")
    return models


def load_dir(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        card = read_card(path)
        if bad := verify(path, card):
            raise ValueError(f"missing or changed model files: {bad}")
        if card["name"] == bundle.NAME:
            for role, spec in card["artifacts"].items():
                kind, ext = ("calibration", "npy") if role.endswith("-reference") else ("onnx", "onnx")
                if spec["file"] != f"{role}.{ext}" or spec["kind"] != kind:
                    raise ValueError(f"Invalid bundle artifact {role}")
            return card, bundle.load(path, card)
        return card, _load_xgb(path, card)
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        xgb.core.XGBoostError,
        ort_errors.Fail,
        ort_errors.InvalidArgument,
        ort_errors.InvalidGraph,
        ort_errors.InvalidProtobuf,
        ort_errors.RuntimeException,
        ort_errors.NotImplemented,
    ) as exc:
        raise ValueError(f"Invalid model in {path}: {exc}") from exc


def register(engine: sa.Engine, path: Path, root: Path | None = None) -> int:
    root = root or models_dir()
    card, _ = load_dir(path)
    row = {
        "name": card["name"],
        "version": card["version"],
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "data_hash": card.get("data_hash"),
        "metrics": card.get("metrics"),
    }
    with engine.begin() as conn:
        return conn.execute(sa.insert(ModelRegistry).values(**row).returning(ModelRegistry.model_id)).scalar_one()


def activate(engine: sa.Engine, name: str, version: str, root: Path | None = None) -> int:
    table = ModelRegistry.__table__
    with engine.begin() as conn:
        row = conn.execute(
            sa.select(table.c.model_id, table.c.path)
            .where(table.c.name == name, table.c.version == version)
            .with_for_update()
        ).one_or_none()
        if row is None:
            raise LookupError(f"{name} {version} is not registered")
        card, _ = load_dir((root or models_dir()) / row.path)
        if (card["name"], card["version"]) != (name, version):
            raise ValueError(f"{row.path} holds {card['name']} {card['version']}")
        model_id = row.model_id
        conn.execute(sa.update(table).where(table.c.name == name, table.c.active).values(active=False))
        conn.execute(sa.update(table).where(table.c.model_id == model_id).values(active=True))
    return model_id


def active_id(engine: sa.Engine, name: str) -> int | None:
    table = ModelRegistry.__table__
    with engine.connect() as conn:
        return conn.execute(
            sa.select(table.c.model_id).where(table.c.name == name, table.c.active)
        ).scalar_one_or_none()


def load_active(engine: sa.Engine, name: str, root: Path | None = None) -> Loaded:
    table = ModelRegistry.__table__
    with engine.connect() as conn:
        row = conn.execute(sa.select(table).where(table.c.name == name, table.c.active)).one_or_none()
    if row is None:
        raise LookupError(f"no active version of {name}")
    card, models = load_dir((root or models_dir()) / row.path)
    if card["name"] != name or card["version"] != row.version:
        raise ValueError(f"{row.path} holds version {card['version']}, registry says {row.version}")
    return Loaded(row.model_id, row.name, row.version, card, models)


def _list(engine: sa.Engine, name: str | None) -> None:
    table = ModelRegistry.__table__
    query = sa.select(table).order_by(table.c.name, table.c.created_at)
    if name:
        query = query.where(table.c.name == name)
    with engine.connect() as conn:
        for row in conn.execute(query):
            print(f"{'*' if row.active else ' '} {row.model_id:>4} {row.name} {row.version} {row.path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("name", nargs="?")
    switch = commands.add_parser("activate")
    switch.add_argument("name")
    switch.add_argument("version")
    args = parser.parse_args(argv)
    engine = get_engine("owner")
    try:
        if args.command == "list":
            _list(engine, args.name)
        else:
            model_id = activate(engine, args.name, args.version)
            print(f"active {args.name}: {args.version} (model_id {model_id})")
    except (LookupError, ValueError) as e:
        print(e)
        return 1
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
