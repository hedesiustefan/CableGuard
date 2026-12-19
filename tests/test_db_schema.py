"""Migration tests against the TimescaleDB from docker compose.

They run in a separate database (`<POSTGRES_DB>_test`), so your development data is never touched,
and are skipped when no TimescaleDB is reachable (e.g. in CI). Run them with the stack up:

    docker compose up -d --wait timescaledb
    uv run pytest tests/test_db_schema.py -v
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import DBAPIError, OperationalError

from cableguard.common.db import EVALUATION_SCHEMA, HYPERTABLES, Base, get_engine

TEST_DB = os.getenv("POSTGRES_DB", "cableguard") + "_test"


def _timescale_available() -> str | None:
    """Return a reason to skip, or None if a TimescaleDB server is reachable."""
    try:
        with get_engine("owner", connect_args={"connect_timeout": 2}).connect() as conn:
            found = conn.execute(sa.text("SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'")).scalar()
    except OperationalError:
        return "no database reachable (start it with: docker compose up -d --wait timescaledb)"
    return None if found else "the database server has no TimescaleDB extension"


pytestmark = pytest.mark.skipif((reason := _timescale_available()) is not None, reason=reason or "")


def _admin(sql: str) -> None:
    """Run CREATE/DROP DATABASE, which cannot run inside a transaction."""
    engine = get_engine("owner", isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(sa.text(sql))
    engine.dispose()


def _tables(engine: sa.Engine) -> set[str]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE table_schema IN ('public', :schema)"
            ),
            {"schema": EVALUATION_SCHEMA},
        )
        return {name if schema == "public" else f"{schema}.{name}" for schema, name in rows}


@pytest.fixture(scope="module")
def migrated() -> Iterator[tuple[Config, sa.Engine]]:
    """A fresh test database, upgraded to the latest migration; dropped again afterwards."""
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


def test_all_model_tables_exist(migrated):
    _, engine = migrated
    assert set(Base.metadata.tables) <= _tables(engine)


def test_hypertables(migrated):
    _, engine = migrated
    with engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT hypertable_name FROM timescaledb_information.hypertables"))
        assert {r[0] for r in rows} == set(HYPERTABLES)


def test_models_match_database(migrated):
    cfg, _ = migrated
    command.check(cfg)  # raises if a model change has no migration yet


def test_app_user_can_write_live_tables(migrated):
    app = get_engine("app")
    try:
        with app.begin() as conn:
            contact_id = conn.execute(
                sa.text("INSERT INTO contacts (first_seen, last_seen) VALUES (now(), now()) RETURNING contact_id")
            ).scalar_one()
            conn.execute(
                sa.text("INSERT INTO decisions (contact_id, ts, route, action) VALUES (:c, now(), 'rules', 'monitor')"),
                {"c": contact_id},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO ais_positions (ts, mmsi, event_id, lat, lon) VALUES (now(), 205000123, :e, 51.4, 3.1)"
                ),
                {"e": uuid.uuid4()},
            )
    finally:
        app.dispose()


@pytest.mark.parametrize(
    "sql",
    [
        pytest.param(f"SELECT * FROM {EVALUATION_SCHEMA}.sim_ground_truth", id="read-ground-truth"),
        pytest.param("UPDATE alembic_version SET version_num = 'x'", id="change-migration-state"),
        pytest.param(
            "INSERT INTO contacts (first_seen, last_seen, status) VALUES (now(), now(), 'unknown')",
            id="invalid-status",
        ),
    ],
)
def test_app_user_is_restricted(migrated, sql):
    app = get_engine("app")
    try:
        with pytest.raises(DBAPIError), app.begin() as conn:
            conn.execute(sa.text(sql))
    finally:
        app.dispose()


def test_downgrade_and_upgrade_again(migrated):
    cfg, engine = migrated
    command.downgrade(cfg, "base")
    assert _tables(engine) == {"alembic_version"}
    command.upgrade(cfg, "head")
    assert set(Base.metadata.tables) <= _tables(engine)
