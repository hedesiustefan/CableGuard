"""Registering simulator runs in TimescaleDB (issue #10).

Like tests/test_db_schema.py: runs in its own throwaway database, is skipped locally when no
TimescaleDB is reachable, and must run in CI (which starts one).
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import DBAPIError, OperationalError

from cableguard.common.db import get_engine
from cableguard.simulator.config import SimConfig
from cableguard.simulator.runs import RunExistsError, finish_run, register_run

TEST_DB = os.getenv("POSTGRES_DB", "cableguard") + "_simtest"


def _database_reachable() -> str | None:
    try:
        with get_engine("owner", connect_args={"connect_timeout": 2}).connect() as conn:
            found = conn.execute(sa.text("SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'")).scalar()
    except OperationalError:
        return "no database reachable (start it with: docker compose up -d --wait timescaledb)"
    return None if found else "the database server has no TimescaleDB extension"


_reason = _database_reachable()
if _reason and os.getenv("CI"):
    raise RuntimeError(f"run registration tests cannot run in CI: {_reason}")
pytestmark = pytest.mark.skipif(_reason is not None, reason=_reason or "")


def _admin(sql: str) -> None:
    engine = get_engine("owner", isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(sa.text(sql))
    engine.dispose()


@pytest.fixture(scope="module")
def owner() -> Iterator[sa.Engine]:
    """A fresh, fully migrated database just for these tests; dropped afterwards."""
    _admin(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
    _admin(f"CREATE DATABASE {TEST_DB}")
    previous = os.environ.get("POSTGRES_DB")
    os.environ["POSTGRES_DB"] = TEST_DB
    engine = get_engine("owner")
    try:
        command.upgrade(Config("alembic.ini"), "head")
        yield engine
    finally:
        engine.dispose()
        if previous is None:
            del os.environ["POSTGRES_DB"]
        else:
            os.environ["POSTGRES_DB"] = previous
        _admin(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")


def config(**overrides) -> SimConfig:
    data = {
        "scenario": "dark_drag",
        "seed": 42,
        "policy": "llm",
        "clock": {"start": "2023-06-19T14:00:00Z", "duration_s": 60},
    }
    return SimConfig.model_validate(data | overrides)


def test_register_writes_the_run_and_its_hidden_config(owner):
    cfg = config(run_id="reg-1")
    assert register_run(cfg, owner) == "reg-1"
    with owner.connect() as conn:
        policy, ended = conn.execute(sa.text("SELECT policy, ended_at FROM scenario_runs WHERE run_id = 'reg-1'")).one()
        scenario, seed, stored = conn.execute(
            sa.text("SELECT scenario, seed, config FROM evaluation.run_configs WHERE run_id = 'reg-1'")
        ).one()
    assert (policy, ended) == ("llm", None)  # not finished yet
    assert (scenario, seed) == ("dark_drag", 42)
    assert stored["fingerprint"] == cfg.fingerprint()


def test_the_same_run_cannot_be_registered_twice(owner):
    register_run(config(run_id="reg-2"), owner)
    with pytest.raises(RunExistsError, match="--run-id"):
        register_run(config(run_id="reg-2", seed=7), owner)
    with owner.connect() as conn:  # the failed attempt changed nothing
        assert conn.execute(sa.text("SELECT seed FROM evaluation.run_configs WHERE run_id = 'reg-2'")).scalar() == 42


def test_finish_sets_the_end_time(owner):
    register_run(config(run_id="reg-3"), owner)
    finish_run("reg-3", owner)
    with owner.connect() as conn:
        assert conn.execute(sa.text("SELECT ended_at FROM scenario_runs WHERE run_id = 'reg-3'")).scalar() is not None


def test_live_services_see_the_run_but_not_its_scenario(owner):
    register_run(config(run_id="reg-4"), owner)
    app = get_engine("app")
    try:
        with app.connect() as conn:
            assert conn.execute(sa.text("SELECT policy FROM scenario_runs WHERE run_id = 'reg-4'")).scalar() == "llm"
        with pytest.raises(DBAPIError), app.connect() as conn:
            conn.execute(sa.text("SELECT scenario FROM evaluation.run_configs"))
    finally:
        app.dispose()
