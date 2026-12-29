"""Shared isolated TimescaleDB fixture for migration and ingestion tests."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import OperationalError

from cableguard.common.db import get_engine
from cableguard.common.events import parse_event
from cableguard.simulator import __main__ as simulator
from cableguard.simulator.config import load_config

TEST_DB = os.getenv("POSTGRES_DB", "cableguard") + "_test"


def _timescale_available() -> str | None:
    """Return a reason to skip, or None if a TimescaleDB server is reachable."""
    try:
        with get_engine("owner", connect_args={"connect_timeout": 2}).connect() as conn:
            found = conn.execute(sa.text("SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'")).scalar()
    except OperationalError:
        return "no database reachable (start it with: docker compose up -d --wait timescaledb)"
    return None if found else "the database server has no TimescaleDB extension"


_reason = _timescale_available()
if _reason and os.getenv("CI"):
    raise RuntimeError(f"schema tests cannot run in CI: {_reason}")


def _admin(sql: str) -> None:
    """Run CREATE/DROP DATABASE, which cannot run inside a transaction."""
    engine = get_engine("owner", isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(sa.text(sql))
    engine.dispose()


@pytest.fixture(scope="module")
def migrated() -> Iterator[tuple[Config, sa.Engine]]:
    """A fresh test database, upgraded to the latest migration; dropped again afterwards."""
    if _reason:
        pytest.skip(_reason)
    _admin(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
    _admin(f"CREATE DATABASE {TEST_DB}")
    previous = os.environ.get("POSTGRES_DB")
    os.environ["POSTGRES_DB"] = TEST_DB  # every engine and Alembic now use the test database
    engine = get_engine("owner")
    try:
        cfg = Config("alembic.ini")
        command.upgrade(cfg, "head")
        yield cfg, engine
    finally:
        engine.dispose()
        if previous is None:
            del os.environ["POSTGRES_DB"]
        else:
            os.environ["POSTGRES_DB"] = previous
        _admin(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")


@pytest.fixture(scope="module")
def smoke_db(request):
    """An explicitly requested smoke test must fail if its database is unavailable."""
    if _reason:
        pytest.fail(_reason)
    return request.getfixturevalue("migrated")


@pytest.fixture
def smoke_scenario():
    return Path("config/sim/smoke.yaml")


@pytest.fixture
def smoke_root():
    with TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture
def smoke_data(smoke_root, monkeypatch, smoke_scenario):
    """A small processed dataset with one distinct acoustic matrix per ten-second window."""
    monkeypatch.setenv("CABLEGUARD_DATA_DIR", str(smoke_root))
    start = load_config(smoke_scenario).clock.start
    day = start.date().isoformat()
    root = smoke_root / "processed"
    folder = root / "days" / day
    folder.mkdir(parents=True)
    windows = pd.DataFrame(
        {
            "ts": pd.date_range(start, periods=60, freq="10s"),
            "das_sample_idx": np.arange(100, 160),
            "day": day,
            "row": np.arange(60),
            "distance_m": np.linspace(1200, 500, 60),
            "ship_type": "Cargo",
            "ship_length_m": 120.0,
            "ship_beam_m": 20.0,
        }
    )
    windows.to_parquet(root / "windows.parquet")
    (root / "manifest.json").write_text(json.dumps({"days": {day: len(windows)}}))
    features = np.full((len(windows), 247, 100), -14.0, dtype=np.float32)
    features[:, 0, 0] = windows.das_sample_idx
    np.save(folder / "X.npy", features)


@pytest.fixture
def dry_run(smoke_root, smoke_scenario):
    def run(*options):
        output = smoke_root / "events.jsonl"
        assert simulator.main([str(smoke_scenario), "--dry-run", str(output), *options]) == 0
        with output.open() as stream:
            for line in stream:
                message = json.loads(line)
                yield parse_event(message["topic"], json.dumps(message["event"]).encode())

    return run
