"""Exported model versions on disk and their rows in model_registry.

python -m cableguard.registry list [name]
python -m cableguard.registry activate <name> <version>
"""

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
import xgboost as xgb

from cableguard.common.db import ModelRegistry, get_engine
from cableguard.etl.dataset import sha256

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


def export(name: str, version: str, models: dict[str, Any], card: dict[str, Any], root: Path | None = None) -> Path:
    root = root or models_dir()
    target = root / name / version
    if target.exists():
        raise FileExistsError(f"{target} already exists; use a new version")
    tmp = target.with_name(f"{version}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    artifacts = {}
    for role, model in models.items():
        kind = next((k for k, cls in LOADERS.items() if type(model) is cls), None)
        if kind is None:
            raise TypeError(f"no export format for {type(model).__name__}")
        file = f"{role}.json"
        model.save_model(tmp / file)
        artifacts[role] = {"file": file, "kind": kind, "sha256": sha256(tmp / file)}
    full = {"name": name, "version": version, "exported_at": datetime.now(UTC).isoformat(), **card}
    full["artifacts"] = artifacts
    (tmp / CARD).write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
    tmp.rename(target)
    return target


def read_card(path: Path) -> dict[str, Any]:
    return json.loads((path / CARD).read_text())


def verify(path: Path) -> list[str]:
    if not (path / CARD).exists():
        return [str(path / CARD)]
    bad = []
    for spec in read_card(path)["artifacts"].values():
        file = path / spec["file"]
        if not file.exists() or sha256(file) != spec["sha256"]:
            bad.append(str(file))
    return bad


def load_dir(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if bad := verify(path):
        raise ValueError(f"missing or changed model files: {bad}")
    card = read_card(path)
    models = {}
    for role, spec in card["artifacts"].items():
        model = LOADERS[spec["kind"]]()
        model.load_model(path / spec["file"])
        models[role] = model
    return card, models


def register(engine: sa.Engine, path: Path, root: Path | None = None) -> int:
    root = root or models_dir()
    card = read_card(path)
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
    if card["version"] != row.version:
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
