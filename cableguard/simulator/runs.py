"""Registering a simulator run in the database.

Every DAS and AIS row has a foreign key to scenario_runs, so the run must exist *before* the first
event is sent, or ingestion cannot store anything. The simulator registers it:
- public.scenario_runs: run id, policy, start and end time, git commit. Live services can read this,
  so it holds nothing that reveals the scenario.
- evaluation.run_configs: scenario name, seed and the full config. Only evaluation can read this
  schema (the live services' database user cannot), so the scenario stays hidden from the agent.

The simulator connects as the database owner, because it is "the world" and is allowed to write
the evaluation schema; live services use the restricted app user.
"""

from __future__ import annotations

import subprocess

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from cableguard.common.db import MaintenanceSchedule, RunConfig, ScenarioRun
from cableguard.simulator.config import SimConfig
from cableguard.simulator.maintenance import generate_schedule


class RunExistsError(RuntimeError):
    """A run with this id is already in the database."""


def git_commit() -> str | None:
    """The commit of the code doing the run (40 hex characters), or None outside a git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def register_run(config: SimConfig, engine: sa.Engine) -> str:
    """Register the run, its hidden config and its public maintenance schedule atomically.

    If the run id already exists, nothing is written and RunExistsError explains what to do.
    The insert itself detects the duplicate (primary key), so two simulators started at the same
    moment with the same id cannot both succeed.
    """
    run_id = config.effective_run_id()
    with engine.begin() as conn:
        try:
            conn.execute(sa.insert(ScenarioRun).values(run_id=run_id, policy=config.policy, git_sha=git_commit()))
        except IntegrityError as e:
            raise RunExistsError(
                f"run {run_id!r} is already in the database. The same config and seed always give the same "
                "run id; to run it again, pass another id with --run-id (e.g. --run-id try-2)."
            ) from e
        conn.execute(
            sa.insert(RunConfig).values(
                run_id=run_id,
                scenario=config.scenario,
                seed=config.seed,
                config={"fingerprint": config.fingerprint(), **config.model_dump(mode="json")},
            )
        )
        schedule = generate_schedule(config)
        if schedule:
            conn.execute(sa.insert(MaintenanceSchedule).values(run_id=run_id), schedule)
    return run_id


def finish_run(run_id: str, engine: sa.Engine) -> None:
    """Mark the run as finished. A run without ended_at was interrupted or crashed."""
    with engine.begin() as conn:
        conn.execute(sa.update(ScenarioRun).where(ScenarioRun.run_id == run_id).values(ended_at=sa.func.now()))
