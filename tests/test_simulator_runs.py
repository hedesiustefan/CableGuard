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

from cableguard.common.db import MaintenanceSchedule, get_engine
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


def test_schedule_is_visible_and_scoped_to_the_run(owner):
    vessel = {
        "mmsi": 205800001,
        "duration_s": 30,
        "vessel_name": "Cable Surveyor",
        "purpose": "Inspection",
        "x_from_m": 100,
        "x_to_m": 800,
    }
    maintenance = {"vessels": [vessel, {"mmsi": 205800002, "duration_s": 60}]}
    cfg = config(run_id="schedule-1", maintenance=maintenance)
    register_run(cfg, owner)
    register_run(config(run_id="schedule-2", maintenance=maintenance, policy="rules"), owner)
    register_run(config(run_id="schedule-empty"), owner)
    with pytest.raises(RunExistsError):
        register_run(config(run_id="schedule-1", seed=7, maintenance=maintenance), owner)
    finish_run("schedule-1", owner)

    table = MaintenanceSchedule.__table__
    app = get_engine("app")
    try:
        with app.connect() as conn:
            query = sa.select(table).order_by(table.c.mmsi)
            rows = conn.execute(query.where(table.c.run_id == "schedule-1")).mappings().all()
            assert len(rows) == 2
            first = rows[0]
            assert all(first[key] == value for key, value in vessel.items() if key != "duration_s")
            assert (first["authorized_to"] - first["authorized_from"]).total_seconds() == 30
            assert rows[1]["x_from_m"] is None and rows[1]["x_to_m"] is None
            for timestamp, expected in [(first["authorized_from"], True), (first["authorized_to"], False)]:
                active = sa.select(table.c.mmsi).where(MaintenanceSchedule.active_at("schedule-1", timestamp))
                assert (vessel["mmsi"] in conn.scalars(active).all()) is expected
            second = conn.execute(query.where(table.c.run_id == "schedule-2")).mappings().all()
            assert [(r["mmsi"], r["authorized_from"], r["authorized_to"]) for r in rows] == [
                (r["mmsi"], r["authorized_from"], r["authorized_to"]) for r in second
            ]
            assert conn.execute(query.where(table.c.run_id == "schedule-empty")).all() == []
    finally:
        app.dispose()


def test_failed_schedule_insert_rolls_back_run_and_config(owner):
    cfg = config(run_id="schedule-fail", maintenance={"vessels": [{"mmsi": 205800001, "duration_s": 30}]})

    def fail_insert(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO maintenance_schedule"):
            raise RuntimeError("schedule insert failed")

    sa.event.listen(owner, "before_cursor_execute", fail_insert)
    try:
        with pytest.raises(RuntimeError, match="schedule insert failed"):
            register_run(cfg, owner)
    finally:
        sa.event.remove(owner, "before_cursor_execute", fail_insert)
    with owner.connect() as conn:
        for table in ("scenario_runs", "evaluation.run_configs", "maintenance_schedule"):
            assert conn.scalar(sa.text(f"SELECT count(*) FROM {table} WHERE run_id = 'schedule-fail'")) == 0
