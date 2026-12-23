"""Tests for the simulator's building blocks: config, random streams, event ids, clock (issue #10)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from cableguard.common.events import AisPositionEvent
from cableguard.simulator.clock import SimClock
from cableguard.simulator.config import ConfigError, SimConfig, load_config
from cableguard.simulator.ids import event_fingerprint, event_id, sequence_fingerprint
from cableguard.simulator.rng import RngStreams

START = datetime(2023, 6, 19, 14, 0, tzinfo=UTC)

VALID_YAML = """
scenario: dark_drag
seed: 42
policy: llm
clock:
  start: 2023-06-19T14:00:00Z
  duration_s: 3600
  speed: 10
"""


def write(tmp_path, text: str):
    path = tmp_path / "scenario.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- config


def test_valid_config_loads(tmp_path):
    cfg = load_config(write(tmp_path, VALID_YAML))
    assert cfg.scenario == "dark_drag" and cfg.seed == 42 and cfg.policy == "llm"
    assert cfg.clock.start == START and cfg.clock.duration_s == 3600 and cfg.clock.speed == 10
    assert not cfg.das.enabled and not cfg.ais.enabled  # sources are off until #11 / #12 exist


def test_overrides_replace_values_and_are_validated(tmp_path):
    path = write(tmp_path, VALID_YAML)
    assert load_config(path, seed=7).seed == 7
    assert load_config(path, seed=None).seed == 42  # None means "not given on the command line"
    with pytest.raises(ConfigError):
        load_config(path, seed=-1)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        pytest.param(("seed: 42", ""), "missing seed", id="missing-seed"),
        pytest.param(("policy: llm", "policy: gpt"), "unknown policy", id="unknown-policy"),
        pytest.param(("scenario: dark_drag", "scenario: Dark Drag!"), "bad scenario name", id="bad-scenario-name"),
        pytest.param(("2023-06-19T14:00:00Z", "2023-06-19T14:00:00"), "start without timezone", id="naive-start"),
        pytest.param(("duration_s: 3600", "duration_s: 0"), "zero duration", id="zero-duration"),
        pytest.param(("speed: 10", "speed: 0"), "zero speed", id="zero-speed"),
        pytest.param(("speed: 10", "speed: fast"), "speed is not a number", id="speed-text"),
        pytest.param(("speed: 10", "speed: 10\n  sped: 5"), "typo in a key", id="unknown-key"),
        pytest.param(("seed: 42", "seed: 42\nrun_id: has spaces"), "bad run id", id="bad-run-id"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path, change, why):
    old, new = change
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, VALID_YAML.replace(old, new)))


@pytest.mark.parametrize("text", ["", "- just\n- a list\n", "scenario: [unclosed"], ids=["empty", "list", "bad-yaml"])
def test_files_that_are_not_a_mapping_are_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, text))


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


def test_speed_max_is_allowed(tmp_path):
    assert load_config(write(tmp_path, VALID_YAML.replace("speed: 10", "speed: max"))).clock.speed == "max"


def test_fingerprint_ignores_speed_broker_and_explicit_run_id(tmp_path):
    base = load_config(write(tmp_path, VALID_YAML))
    other = base.model_copy(
        update={
            "clock": base.clock.model_copy(update={"speed": "max"}),
            "broker": base.broker.model_copy(update={"bootstrap_servers": "elsewhere:9092"}),
            "run_id": "my-second-try",
        }
    )
    assert other.fingerprint() == base.fingerprint()


def test_fingerprint_changes_with_anything_that_changes_events(tmp_path):
    base = load_config(write(tmp_path, VALID_YAML))
    for changed in (
        load_config(write(tmp_path, VALID_YAML), seed=43),
        load_config(write(tmp_path, VALID_YAML.replace("duration_s: 3600", "duration_s: 60"))),
        load_config(write(tmp_path, VALID_YAML.replace("scenario: dark_drag", "scenario: baseline"))),
    ):
        assert changed.fingerprint() != base.fingerprint()


def test_default_run_id_is_opaque_and_deterministic(tmp_path):
    cfg = load_config(write(tmp_path, VALID_YAML))
    run_id = cfg.effective_run_id()
    assert run_id == load_config(write(tmp_path, VALID_YAML)).effective_run_id()  # same config, same id
    assert run_id.startswith("run-") and len(run_id) <= 64
    assert "dark" not in run_id and "drag" not in run_id and "42" not in run_id  # reveals nothing
    assert load_config(write(tmp_path, VALID_YAML), seed=43).effective_run_id() != run_id
    assert load_config(write(tmp_path, VALID_YAML.replace("policy: llm", "policy: rules"))).effective_run_id() != run_id
    assert SimConfig.model_validate(cfg.model_dump() | {"run_id": "try-2"}).effective_run_id() == "try-2"


# ---------------------------------------------------------------- random streams


def test_same_seed_same_numbers():
    assert np.array_equal(RngStreams(42).get("ais").random(5), RngStreams(42).get("ais").random(5))


def test_different_seed_or_name_gives_different_numbers():
    base = RngStreams(42).get("ais").random(5)
    assert not np.array_equal(base, RngStreams(43).get("ais").random(5))
    assert not np.array_equal(base, RngStreams(42).get("das").random(5))


def test_streams_do_not_depend_on_creation_order_or_each_other():
    a = RngStreams(42)
    a.get("das").random(1000)  # heavy use of one stream ...
    ais_after = a.get("ais").random(5)
    ais_alone = RngStreams(42).get("ais").random(5)
    assert np.array_equal(ais_after, ais_alone)  # ... does not shift another one


def test_same_name_returns_the_same_continuing_stream():
    rng = RngStreams(42)
    first, second = rng.get("ais").random(), rng.get("ais").random()
    assert first != second
    assert rng.get("ais") is rng.get("ais")


# ---------------------------------------------------------------- ids and fingerprints


def test_event_ids_are_deterministic_and_distinct():
    assert event_id("run-a", "das", 1) == event_id("run-a", "das", 1)
    ids = {event_id(r, s, n) for r in ("run-a", "run-b") for s in ("das", "ais") for n in range(100)}
    assert len(ids) == 2 * 2 * 100


def ais_event(**overrides) -> AisPositionEvent:
    fields = dict(
        event_id=event_id("run-a", "ais", 0), run_id="run-a", ts=START, emit_at=START, mmsi=205000123, lat=51.4, lon=3.1
    )
    return AisPositionEvent(**(fields | overrides))


def test_fingerprint_ignores_only_the_wall_clock_send_time():
    a = ais_event(produced_at=START)
    assert event_fingerprint(a) == event_fingerprint(ais_event(produced_at=START + timedelta(hours=5)))
    assert event_fingerprint(a) != event_fingerprint(ais_event(lat=51.5))
    assert event_fingerprint(a) != event_fingerprint(ais_event(event_id=event_id("run-a", "ais", 1)))
    # the *simulated* send time is part of the content: a late copy is a different event
    assert event_fingerprint(a) != event_fingerprint(ais_event(emit_at=START + timedelta(seconds=30)))


def test_sequence_fingerprint_depends_on_order():
    a, b = ais_event(), ais_event(lat=51.5)
    assert sequence_fingerprint([a, b]) == sequence_fingerprint([a, b])
    assert sequence_fingerprint([a, b]) != sequence_fingerprint([b, a])


# ---------------------------------------------------------------- clock


class FakeTime:
    """Stands in for time.monotonic / time.sleep: sleeping just advances the fake clock."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


def test_clock_paces_simulated_time_by_speed():
    fake = FakeTime()
    clock = SimClock(START, 10, now=fake.now, sleep=fake.sleep)
    clock.begin()
    assert clock.wait_until(START + timedelta(seconds=60)) == 0.0
    assert fake.slept == [pytest.approx(6.0)]  # 60 simulated s at 10x = 6 real s
    clock.wait_until(START + timedelta(seconds=70))
    assert fake.slept[-1] == pytest.approx(1.0)


def test_clock_reports_lag_instead_of_sleeping_when_behind():
    fake = FakeTime()
    clock = SimClock(START, 1, now=fake.now, sleep=fake.sleep)
    clock.begin()
    fake.t += 25  # the run spent 25 real seconds on something
    assert clock.wait_until(START + timedelta(seconds=10)) == pytest.approx(15.0)
    assert fake.slept == []


def test_clock_at_max_speed_never_waits():
    fake = FakeTime()
    clock = SimClock(START, "max", now=fake.now, sleep=fake.sleep)
    clock.begin()
    assert clock.wait_until(START + timedelta(days=3)) == 0.0
    assert fake.slept == []


def test_clock_must_be_started_first():
    with pytest.raises(RuntimeError, match="begin"):
        SimClock(START, 1).wait_until(START)
