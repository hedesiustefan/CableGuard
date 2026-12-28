"""Valid and invalid examples for every event type (issue #7)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from cableguard.common.constants import ACTIONS, FEATURE_BANDS, FEATURE_CHANNELS
from cableguard.common.events import (
    EVENT_TYPES,
    ActionEvent,
    AisPositionEvent,
    DasWindowEvent,
    RejectedEvent,
    parse_event,
)

# 14:02:10 in UTC+2, i.e. 12:02:10 UTC (the worked example in docs/architecture.md)
TS = datetime(2023, 6, 19, 14, 2, 10, tzinfo=timezone(timedelta(hours=2)))
RUN = "run-0001"


def log_energy() -> np.ndarray:
    """A realistic window: log-energies around -14, so mostly negative."""
    return np.random.default_rng(42).normal(-14, 1, (FEATURE_CHANNELS, FEATURE_BANDS)).astype(np.float32)


def das(**overrides) -> DasWindowEvent:
    fields = dict(ts=TS, emit_at=TS, run_id=RUN, das_sample_idx=31412, features=log_energy())
    return DasWindowEvent.from_array(**(fields | overrides))


def ais(**overrides) -> AisPositionEvent:
    fields = dict(
        ts=TS, emit_at=TS, run_id=RUN, mmsi=205000123, lat=51.4, lon=3.1, sog=1.5, cog=90.0, heading=92.0, nav_status=0
    )
    return AisPositionEvent(**(fields | overrides))


def action(**overrides) -> ActionEvent:
    fields = dict(
        ts=TS, run_id=RUN, decision_id=507, contact_id=81, action="coast_guard_alert", justification="no AIS, see #81"
    )
    return ActionEvent(**(fields | overrides))


def rejected(**overrides) -> RejectedEvent:
    fields = dict(ts=TS, topic="ais.position", reason="lat out of range", payload={"lat": 91})
    return RejectedEvent(**(fields | overrides))


def as_json(event, **changes) -> str:
    """The event's JSON with some fields changed, as a producer might have sent it."""
    return json.dumps(json.loads(event.to_bytes()) | changes)


# ---------------------------------------------------------------- valid events


@pytest.mark.parametrize("make", [das, ais, action, rejected], ids=["das", "ais", "action", "rejected"])
def test_round_trip_through_bytes(make):
    event = make()
    assert parse_event(event.TOPIC, event.to_bytes()) == event


def test_every_topic_has_an_event_type():
    assert set(EVENT_TYPES) == {"das.window", "ais.position", "actions", "ingest.rejected"}


def test_common_fields():
    first, second = ais(), ais()
    assert first.event_id != second.event_id  # generated per event
    assert first.schema_version == 2
    assert first.ts == datetime(2023, 6, 19, 12, 2, 10, tzinfo=UTC)
    assert first.ts.utcoffset() == timedelta(0)  # stored in UTC
    assert first.produced_at.utcoffset() == timedelta(0)


def test_simulator_events_carry_simulated_send_time():
    # On time: sent the moment it happened. Late: happened at TS, sent 30 s later in simulated time.
    assert ais().emit_at == ais().ts == TS
    late = ais(emit_at=TS + timedelta(seconds=30))
    assert late.ts == TS and late.emit_at == TS + timedelta(seconds=30)
    assert parse_event("ais.position", late.to_bytes()).emit_at == late.emit_at  # survives the broker


@pytest.mark.parametrize("make", [ais, das], ids=["ais", "das"])
def test_an_event_cannot_be_sent_before_it_happens(make):
    with pytest.raises(ValidationError, match="cannot be sent before it happens"):
        make(emit_at=TS - timedelta(seconds=1))


def test_actions_have_no_emit_at():
    # Only the simulator's events have a simulated send time; actions are produced live by the decision layer.
    with pytest.raises(ValidationError):
        action(emit_at=TS)


def test_events_are_immutable():
    with pytest.raises(ValidationError):
        ais().lat = 50.0


def test_das_features_survive_unchanged():
    event = das()
    restored = parse_event("das.window", event.to_bytes()).features_array()
    assert restored.shape == (FEATURE_CHANNELS, FEATURE_BANDS)
    assert restored.dtype == np.float32
    np.testing.assert_array_equal(restored, log_energy())


def test_das_accepts_float64_input_and_stays_under_broker_limit():
    event = DasWindowEvent.from_array(
        ts=TS, emit_at=TS, run_id=RUN, das_sample_idx=0, features=log_energy().astype(np.float64)
    )
    assert event.features_array().dtype == np.float32
    assert len(event.to_bytes()) < 1_000_000  # Redpanda's default maximum message size is 1 MB


def test_ais_not_available_codes_become_none():
    event = ais(sog=102.3, cog=360, heading=511)
    assert (event.sog, event.cog, event.heading) == (None, None, None)


def test_ais_optional_fields_may_be_missing():
    event = AisPositionEvent(ts=TS, emit_at=TS, run_id=RUN, mmsi=205000123, lat=51.4, lon=3.1)
    assert event.sog is None and event.ship_type is None


def test_ais_keyed_by_mmsi_and_actions_by_contact():
    assert ais().key() == b"205000123"
    assert action().key() == b"81"
    assert das().key() is None  # single partition, order is guaranteed anyway


@pytest.mark.parametrize("name", ACTIONS)
def test_all_five_actions_are_accepted(name):
    assert action(action=name).action == name


def test_action_for_a_dark_contact_has_no_mmsi():
    event = action(mmsi=None, position_m=1450.0)
    assert event.mmsi is None and event.position_m == 1450.0


def test_rejected_keeps_unparseable_input_as_text():
    event = rejected(payload=None, raw="{not json", source_event_id=uuid.uuid4())
    assert parse_event("ingest.rejected", event.to_bytes()) == event


# ---------------------------------------------------------------- invalid events


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: ais(ts=datetime(2023, 6, 19, 12, 0)), id="time-without-timezone"),
        pytest.param(lambda: ais(lat=91), id="lat-above-90"),
        pytest.param(lambda: ais(lon=-181), id="lon-below-minus-180"),
        pytest.param(lambda: ais(lon=float("nan")), id="nan-coordinate"),
        pytest.param(lambda: ais(mmsi=12345678), id="mmsi-8-digits"),
        pytest.param(lambda: ais(sog=-1), id="negative-speed"),
        pytest.param(lambda: ais(sog=150), id="speed-above-ais-max"),
        pytest.param(lambda: ais(heading=400), id="heading-above-359"),
        pytest.param(lambda: ais(nav_status=16), id="nav-status-above-15"),
        pytest.param(lambda: ais(ship_type="x" * 51), id="ship-type-too-long"),
        pytest.param(lambda: ais(length=0), id="zero-length"),
        pytest.param(lambda: ais(speed=3), id="unknown-field"),
        pytest.param(lambda: action(action="sink_it"), id="unknown-action"),
        pytest.param(lambda: action(justification=""), id="empty-justification"),
        pytest.param(lambda: action(decision_id=0), id="decision-id-zero"),
        pytest.param(lambda: rejected(reason=""), id="rejected-without-reason"),
        pytest.param(lambda: ais(run_id=""), id="empty-run-id"),
        pytest.param(lambda: action(run_id="r" * 65), id="run-id-longer-than-db-column"),
    ],
)
def test_invalid_fields_are_rejected(make):
    with pytest.raises(ValidationError):
        make()


@pytest.mark.parametrize(
    "features",
    [
        pytest.param(np.zeros((250, FEATURE_BANDS)), id="noisy-channels-not-removed"),
        pytest.param(np.zeros((FEATURE_BANDS, FEATURE_CHANNELS)), id="transposed"),
        pytest.param(np.full((FEATURE_CHANNELS, FEATURE_BANDS), np.nan), id="nan"),
        pytest.param(np.full((FEATURE_CHANNELS, FEATURE_BANDS), -np.inf), id="log-of-zero"),
    ],
)
def test_invalid_das_features_are_rejected(features):
    with pytest.raises((ValueError, ValidationError)):
        DasWindowEvent.from_array(ts=TS, emit_at=TS, run_id=RUN, das_sample_idx=0, features=features)


@pytest.mark.parametrize(
    ("topic", "message"),
    [
        pytest.param("das.window", lambda: as_json(das(), features=das().features[:1000]), id="das-truncated"),
        pytest.param("das.window", lambda: as_json(das(), features="%%%"), id="das-not-base64"),
        pytest.param("das.window", lambda: as_json(das(), das_sample_idx=-1), id="das-negative-index"),
        pytest.param("das.window", lambda: as_json(das(), run_id=None), id="das-without-run-id"),
        pytest.param("actions", lambda: as_json(action(), run_id=None), id="action-without-run-id"),
        pytest.param("ais.position", lambda: as_json(ais(), schema_version=3), id="unknown-schema-version"),
        pytest.param("ais.position", lambda: as_json(ais(), schema_version=1), id="old-v1-message-without-emit-at"),
        pytest.param("ais.position", lambda: as_json(ais(), emit_at=None), id="ais-missing-emit-at"),
        pytest.param("das.window", lambda: as_json(das(), emit_at=None), id="das-missing-emit-at"),
        pytest.param("ais.position", lambda: as_json(ais(), event_id="not-a-uuid"), id="bad-event-id"),
        pytest.param("ais.position", lambda: as_json(ais(), ts=None), id="missing-ts"),
        pytest.param("ais.position", lambda: as_json(das()), id="das-message-on-ais-topic"),
        pytest.param("ais.position", lambda: b"{not json", id="not-json"),
    ],
)
def test_invalid_messages_are_rejected(topic, message):
    with pytest.raises(ValidationError):
        parse_event(topic, message())


def test_unknown_topic_is_rejected():
    with pytest.raises(ValueError, match="unknown topic"):
        parse_event("weather", ais().to_bytes())
