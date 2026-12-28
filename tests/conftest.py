"""Shared isolated TimescaleDB fixture for migration and ingestion tests."""

import os
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import OperationalError

from cableguard.common.db import get_engine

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
