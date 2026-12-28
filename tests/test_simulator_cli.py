"""Tests for the simulator command line (issue #10). Dry runs only: no database, no Redpanda."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

import cableguard.simulator.__main__ as cli
from cableguard.common.events import AisPositionEvent
from cableguard.simulator.config import load_config
from cableguard.simulator.sources import RunContext, Source

EXAMPLE = Path("config/sim/example.yaml")


class OneVessel(Source):
    """Stand-in for the real sources (#11, #12): one vessel reporting every 30 s with a random latitude."""

    name = "test_vessel"

    def events(self, ctx: RunContext) -> Iterator[AisPositionEvent]:
        rng = ctx.rng.get(self.name)
        for seq in range(int((ctx.end - ctx.start).total_seconds() // 30)):
            ts = ctx.start + timedelta(seconds=30 * seq)
            yield AisPositionEvent(
                event_id=ctx.event_id(self.name, seq),
                run_id=ctx.run_id,
                ts=ts,
                emit_at=ts,
                mmsi=205000123,
                lat=51.0 + rng.random(),
                lon=3.1,
            )


def events_without_send_time(path: Path) -> list[dict]:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        del line["event"]["produced_at"]  # the only field that differs between runs by nature
    return lines


def test_example_config_is_valid():
    config = load_config(EXAMPLE)
    assert config.scenario == "example" and not config.das.enabled and not config.ais.enabled


def test_dry_run_of_the_example_succeeds(tmp_path):
    out = tmp_path / "events.jsonl"
    assert cli.main([str(EXAMPLE), "--dry-run", str(out), "--speed", "max"]) == 0
    assert out.exists()


def test_dry_run_is_reproducible_and_seed_dependent(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "build_sources", lambda config: [OneVessel()])
    runs = {}
    for name, extra in [("a", []), ("b", []), ("other_seed", ["--seed", "7"])]:
        out = tmp_path / f"{name}.jsonl"
        assert cli.main([str(EXAMPLE), "--dry-run", str(out), "--speed", "max", *extra]) == 0
        runs[name] = events_without_send_time(out)
    assert len(runs["a"]) == 120  # one simulated hour, one report every 30 s
    assert runs["a"] == runs["b"]
    assert runs["a"] != runs["other_seed"]
    assert {line["topic"] for line in runs["a"]} == {"ais.position"}


def test_ais_without_processed_data_reports_setup_step(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("CABLEGUARD_DATA_DIR", str(tmp_path))
    config = tmp_path / "with_ais.yaml"
    config.write_text(EXAMPLE.read_text(encoding="utf-8").replace("ais:\n  enabled: false", "ais:\n  enabled: true"))
    assert cli.main([str(config), "--dry-run", str(tmp_path / "x.jsonl")]) == 1
    assert "make etl" in caplog.text


def test_invalid_config_exits_with_code_2(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("scenario: bad\nseed: -1\n")
    assert cli.main([str(config), "--dry-run", str(tmp_path / "x.jsonl")]) == 2


def test_command_line_overrides():
    args = cli.parse_args([str(EXAMPLE), "--seed", "7", "--speed", "max", "--run-id", "try-2"])
    config = cli.load(args)
    assert (config.seed, config.clock.speed, config.effective_run_id()) == (7, "max", "try-2")
    assert cli.load(cli.parse_args([str(EXAMPLE), "--speed", "2.5"])).clock.speed == 2.5


@pytest.mark.parametrize("speed", ["fast", "0", "-3"])
def test_invalid_speed_is_rejected(speed):
    with pytest.raises((SystemExit, Exception)):
        cli.load(cli.parse_args([str(EXAMPLE), "--speed", speed]))


def test_a_database_error_gives_a_hint_instead_of_a_traceback(tmp_path, monkeypatch, caplog):
    import sqlalchemy as sa

    class NoBroker:  # stand-ins, so the test needs neither Redpanda nor a database
        def __init__(self, *args, **kwargs): ...
        def start(self): ...
        def stop(self): ...
        def close(self): ...

    def missing_table(config, engine):
        raise sa.exc.ProgrammingError(
            "INSERT INTO scenario_runs ...", {}, Exception('relation "scenario_runs" does not exist')
        )

    monkeypatch.setattr(cli, "KafkaSink", NoBroker)
    monkeypatch.setattr(cli, "ActionListener", NoBroker)
    monkeypatch.setattr(cli, "register_run", missing_table)
    assert cli.main([str(EXAMPLE), "--speed", "max"]) == 1
    assert "scenario_runs" in caplog.text and "alembic upgrade head" in caplog.text
