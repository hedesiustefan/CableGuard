"""Seeded maintenance windows and scenario validation (issue #13)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cableguard.simulator import __main__ as cli
from cableguard.simulator.config import ConfigError, load_config
from cableguard.simulator.maintenance import generate_schedule

SCENARIO = """scenario: maintenance
seed: 42
policy: rules
clock: {start: 2023-06-20T01:59:30+02:00, duration_s: 600}
"""
VESSEL = "{mmsi: 205800001, duration_s: 60}"


def scenario(tmp_path, vessels, **overrides):
    path = tmp_path / "scenario.yaml"
    path.write_text(SCENARIO + f"maintenance: {{vessels: [{vessels}]}}\n")
    return load_config(path, **overrides)


def test_seeded_windows_are_independent_of_run_settings_and_other_vessels(tmp_path):
    config = scenario(tmp_path, VESSEL)
    rows = generate_schedule(config)
    assert rows == generate_schedule(config)
    assert rows != generate_schedule(scenario(tmp_path, VESSEL, seed=7))
    other = scenario(
        tmp_path, VESSEL, policy="llm", run_id="retry", clock={**config.clock.model_dump(), "speed": "max"}
    )
    assert rows == generate_schedule(other)
    extra = scenario(tmp_path, "{mmsi: 205800002, duration_s: 30}, " + VESSEL)
    assert generate_schedule(extra)[1:] == rows
    start = datetime(2023, 6, 19, 23, 59, 30, tzinfo=UTC)
    window = rows[0]
    assert start <= window["authorized_from"] < window["authorized_to"] <= start + timedelta(seconds=600)
    assert (window["authorized_from"] - start).total_seconds().is_integer()
    assert window["authorized_to"] - window["authorized_from"] == timedelta(seconds=60)


def test_full_run_crosses_midnight_in_utc(tmp_path):
    config = scenario(tmp_path, "{mmsi: 205800001, duration_s: 600, x_from_m: 0, x_to_m: 2553}")
    [window] = generate_schedule(config)
    assert window["authorized_from"] == datetime(2023, 6, 19, 23, 59, 30, tzinfo=UTC)
    assert window["authorized_to"] == datetime(2023, 6, 20, 0, 9, 30, tzinfo=UTC)
    assert window["authorized_from"].tzinfo is UTC
    assert window["authorized_to"].tzinfo is UTC


def test_empty_schedule_preserves_legacy_fingerprint(tmp_path):
    path = tmp_path / "original.yaml"
    path.write_text(SCENARIO)
    original = load_config(path)
    empty = scenario(tmp_path, "")
    assert generate_schedule(original) == generate_schedule(empty) == []
    assert original.effective_run_id() == empty.effective_run_id()
    assert original.effective_run_id() != scenario(tmp_path, VESSEL).effective_run_id()
    assert load_config(Path("config/sim/example.yaml")).effective_run_id() == "run-01399cb9fbad"


@pytest.mark.parametrize(
    "vessels",
    [
        VESSEL + ", " + VESSEL,
        "{mmsi: 123, duration_s: 60}",
        "{mmsi: 205800001, duration_s: 0}",
        "{mmsi: 205800001, duration_s: 1.5}",
        "{mmsi: 205800001, duration_s: 601}",
        "{mmsi: 205800001, duration_s: 60, x_from_m: 10}",
        "{mmsi: 205800001, duration_s: 60, x_to_m: 10}",
        "{mmsi: 205800001, duration_s: 60, x_from_m: 10, x_to_m: 10}",
        "{mmsi: 205800001, duration_s: 60, x_from_m: 20, x_to_m: 10}",
        "{mmsi: 205800001, duration_s: 60, x_from_m: -1, x_to_m: 10}",
        "{mmsi: 205800001, duration_s: 60, x_from_m: 0, x_to_m: 2554}",
        "{mmsi: 205800001, duration_s: 60, vessel_name: " + "a" * 101 + "}",
        "{mmsi: 205800001, duration_s: 60, purpose: " + "a" * 101 + "}",
    ],
)
def test_invalid_maintenance_yaml(tmp_path, vessels):
    with pytest.raises(ConfigError):
        scenario(tmp_path, vessels)


def test_dry_run_with_schedule_never_registers_a_run(tmp_path, monkeypatch):
    scenario(tmp_path, VESSEL)
    monkeypatch.setattr(cli, "register_run", lambda *args: pytest.fail("dry run registered a run"))
    output = tmp_path / "events.jsonl"
    assert cli.main([str(tmp_path / "scenario.yaml"), "--dry-run", str(output)]) == 0
    assert output.read_text() == ""
