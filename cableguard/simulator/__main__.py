"""Command line: run one simulator scenario.

    uv run python -m cableguard.simulator config/sim/example.yaml
    uv run python -m cableguard.simulator config/sim/example.yaml --seed 7 --speed max
    uv run python -m cableguard.simulator config/sim/example.yaml --dry-run out/events.jsonl

A normal run registers itself in the database, sends to Redpanda and listens for actions.
A dry run writes the events to a file instead and touches neither the database nor Redpanda.
Details: docs/simulator.md
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from cableguard.simulator.actions import ActionFilter, ActionInbox, ActionListener
from cableguard.simulator.clock import SimClock
from cableguard.simulator.config import ConfigError, SimConfig, load_config
from cableguard.simulator.engine import SourceError, run_sources
from cableguard.simulator.runs import RunExistsError, finish_run, register_run
from cableguard.simulator.sinks import JsonlSink, KafkaSink, Sink, SinkError
from cableguard.simulator.sources import RunContext, Source

log = logging.getLogger("cableguard.simulator")

# Which issue adds each source. Until then, enabling it in a config is an error, not a silent no-op.
PLANNED_SOURCES = {"das": "#11 (DAS replayer)", "ais": "#12 (AIS generator)"}


def build_sources(config: SimConfig) -> list[Source]:
    """The sources enabled in the config, in a fixed order (the order breaks ties between equal times)."""
    sources: list[Source] = []
    for name, issue in PLANNED_SOURCES.items():
        if getattr(config, name).enabled:
            raise ConfigError(f"source '{name}' is enabled, but it is not implemented yet: it comes with issue {issue}")
    return sources


def _speed(text: str) -> float | str:
    if text == "max":
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"speed must be a number or 'max', got {text!r}") from None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m cableguard.simulator", description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path, help="scenario file, e.g. config/sim/example.yaml")
    ap.add_argument("--seed", type=int, help="override the seed in the config")
    ap.add_argument("--speed", type=_speed, help="override the speed: a number (10 = ten times faster) or 'max'")
    ap.add_argument("--run-id", help="explicit run id, to run the same config again into the same database")
    ap.add_argument(
        "--dry-run", type=Path, metavar="FILE", help="write events to a .jsonl file; no database, no Redpanda"
    )
    return ap.parse_args(argv)


def load(args: argparse.Namespace) -> SimConfig:
    config = load_config(args.config, seed=args.seed, run_id=args.run_id)
    if args.speed is not None:
        # Speed sits inside `clock`; rebuilding through model_validate re-runs every check on the new value.
        data = config.model_dump()
        data["clock"]["speed"] = args.speed
        config = SimConfig.model_validate(data)
    return config


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        config = load(args)
        sources = build_sources(config)
    except ConfigError as e:
        log.error("%s", e)
        return 2

    ctx = RunContext.from_config(config)
    if not sources:
        log.warning("no sources are enabled in %s: the run will send no events", args.config)
    log.info("run %s: %s to %s at speed %s", ctx.run_id, ctx.start, ctx.end, config.clock.speed)

    engine = None
    listener: ActionListener | None = None
    inbox: ActionInbox | None = None
    sink: Sink | None = None
    try:
        if args.dry_run:
            sink = JsonlSink(args.dry_run)
        else:
            # Connect to Redpanda first and register the run last: if the broker is down, nothing is
            # written to the database, so the same config can simply be run again once it is up.
            sink = KafkaSink(config.broker.bootstrap_servers)
            inbox = ActionInbox()
            listener = ActionListener(config.broker.bootstrap_servers, ActionFilter(ctx.run_id, inbox))
            listener.start()
            from cableguard.common.db import get_engine  # imported here: a dry run needs no database settings

            engine = get_engine("owner")
            register_run(config, engine)  # before the first event: ingestion needs the run to exist

        stats = run_sources(sources, ctx, sink, SimClock(ctx.start, config.clock.speed), inbox)
    except (RunExistsError, SinkError, SourceError) as e:
        log.error("%s", e)
        return 1
    except SQLAlchemyError as e:
        # Database down, or a schema older than the code (e.g. "relation scenario_runs does not exist").
        log.error(
            "database error: %s\nIs TimescaleDB running and migrated? Run: docker compose up -d --wait timescaledb "
            "and uv run alembic upgrade head. If `alembic current` already says (head) but tables are missing, the "
            "database was created by an older version of a migration: see 'Reset the database' in docs/database.md.",
            getattr(e, "orig", None) or e,
        )
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted: run %s is left unfinished (scenario_runs.ended_at stays empty)", ctx.run_id)
        return 130
    finally:
        # Always release the connections, also after an error or Ctrl+C.
        if listener is not None:
            listener.stop()
        if sink is not None:
            sink.close()

    if engine is not None:
        finish_run(ctx.run_id, engine)
    log.info("done: %d events, max lag %.1f s", stats.total_sent, stats.max_lag_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
