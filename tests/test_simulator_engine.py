"""Tests for the simulator engine, sinks and action listener (issue #10). No broker needed."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from cableguard.common.events import ActionEvent, AisPositionEvent
from cableguard.simulator.actions import ActionFilter, ActionInbox, ActionListener
from cableguard.simulator.clock import SimClock
from cableguard.simulator.config import SimConfig
from cableguard.simulator.engine import SourceError, run_sources
from cableguard.simulator.ids import sequence_fingerprint
from cableguard.simulator.sinks import JsonlSink, KafkaSink, ListSink, SinkError
from cableguard.simulator.sources import RunContext, Source

START = datetime(2023, 6, 19, 14, 0, tzinfo=UTC)


def make_ctx(seed: int = 42, duration_s: float = 60, run_id: str | None = None) -> RunContext:
    config = SimConfig.model_validate(
        {
            "scenario": "test",
            "seed": seed,
            "policy": "rules",
            "run_id": run_id,
            "clock": {"start": START, "duration_s": duration_s, "speed": "max"},
        }
    )
    return RunContext.from_config(config)


class TickSource(Source):
    """Test source: one AIS report every `every_s` simulated seconds, with a random position.

    The position comes from the run's random stream, so the output depends on the seed, like a real source.
    """

    def __init__(self, name: str, every_s: float, mmsi: int, offset_s: float = 0.0) -> None:
        self.name = name
        self.every_s = every_s
        self.mmsi = mmsi
        self.offset_s = offset_s
        self.actions: list[ActionEvent] = []

    def events(self, ctx: RunContext) -> Iterator[AisPositionEvent]:
        rng = ctx.rng.get(self.name)
        seq = 0
        while True:  # endless on purpose: the engine must cut it off at the end of the run
            ts = ctx.start + timedelta(seconds=self.offset_s + seq * self.every_s)
            lat = 51.0 + rng.random() * 0.1 + (0.5 if self.actions else 0.0)  # an action moves the vessel north
            event = AisPositionEvent(
                event_id=ctx.event_id(self.name, seq),
                run_id=ctx.run_id,
                ts=ts,
                emit_at=ts,
                mmsi=self.mmsi,
                lat=lat,
                lon=3.1,
            )
            yield event
            seq += 1

    def on_action(self, action: ActionEvent, ctx: RunContext) -> None:
        self.actions.append(action)


def run_ticks(ctx: RunContext, clock: SimClock | None = None, inbox: ActionInbox | None = None) -> ListSink:
    sink = ListSink()
    sources = [TickSource("a", 10, 205000001), TickSource("b", 15, 205000002)]
    run_sources(sources, ctx, sink, clock or SimClock(ctx.start, "max"), inbox)
    return sink


# ---------------------------------------------------------------- order and reproducibility


def test_events_are_merged_in_time_order_with_a_fixed_tie_break():
    sink = run_ticks(make_ctx(duration_s=60))
    times_and_vessels = [(e.ts - START).total_seconds() for e in sink.events], [e.mmsi for e in sink.events]
    # a: 0,10,20,30,40,50  b: 0,15,30,45 -> at 0 and 30 both emit; "a" is listed first, so it goes first
    assert times_and_vessels[0] == [0, 0, 10, 15, 20, 30, 30, 40, 45, 50]
    assert times_and_vessels[1][:2] == [205000001, 205000002]


def test_same_config_and_seed_give_the_same_events():
    assert sequence_fingerprint(run_ticks(make_ctx()).events) == sequence_fingerprint(run_ticks(make_ctx()).events)


def test_another_seed_gives_other_events():
    assert sequence_fingerprint(run_ticks(make_ctx(seed=1)).events) != sequence_fingerprint(
        run_ticks(make_ctx()).events
    )


class FakeTime:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def test_speed_does_not_change_the_events():
    ctx = make_ctx()
    fake = FakeTime()
    paced = run_ticks(ctx, SimClock(ctx.start, 10, now=fake.now, sleep=fake.sleep))
    assert sequence_fingerprint(paced.events) == sequence_fingerprint(run_ticks(make_ctx()).events)
    assert fake.t == pytest.approx(5.0)  # last event at 50 simulated s, at 10x = 5 real s


def test_endless_sources_stop_at_the_end_of_the_run():
    events = run_ticks(make_ctx(duration_s=30)).events
    assert max(e.ts for e in events) < START + timedelta(seconds=30)  # end is exclusive


# ---------------------------------------------------------------- broken sources are stopped


class ScriptedSource(Source):
    """Test source that sends exactly the given events: (emit_at, field overrides)."""

    def __init__(self, name: str, script: list[tuple[datetime, dict]]) -> None:
        self.name = name
        self.script = script

    def events(self, ctx: RunContext) -> Iterator[AisPositionEvent]:
        for seq, (emit_at, overrides) in enumerate(self.script):
            fields = dict(
                event_id=ctx.event_id(self.name, seq),
                run_id=ctx.run_id,
                ts=emit_at,
                emit_at=emit_at,
                mmsi=205000001,
                lat=51.0,
                lon=3.1,
            )
            yield AisPositionEvent(**(fields | overrides))


def run_script(*script) -> ListSink:
    sink = ListSink()
    run_sources([ScriptedSource("s", list(script))], make_ctx(), sink, SimClock(START, "max"))
    return sink


@pytest.mark.parametrize(
    ("script", "match"),
    [
        pytest.param([(START + timedelta(seconds=10), {}), (START, {})], "back in time", id="back-in-time"),
        pytest.param([(START - timedelta(seconds=1), {})], "before the run starts", id="before-start"),
        pytest.param([(START, {"run_id": "another-run"})], "for run", id="wrong-run"),
    ],
)
def test_rule_breaking_sources_stop_the_run(script, match):
    with pytest.raises(SourceError, match=match):
        run_script(*script)


@pytest.mark.parametrize(
    "script",
    [
        pytest.param([(START, {"ts": START + timedelta(seconds=5)})], id="sent-before-it-happens"),
        pytest.param([(datetime(2023, 6, 19, 14, 0), {"ts": START})], id="send-time-without-timezone"),
    ],
)
def test_events_the_schema_forbids_cannot_even_be_built(script):
    # The event schema (emit_at >= ts, timezones) stops these inside the source, before the engine sees them.
    with pytest.raises(ValidationError):
        run_script(*script)


def test_a_source_must_yield_simulator_events():
    class Wrong(Source):
        name = "wrong"

        def events(self, ctx):
            yield ActionEvent(run_id=ctx.run_id, ts=START, decision_id=1, contact_id=1, action="log", justification="x")

    with pytest.raises(SourceError, match="not a simulator event"):
        run_sources([Wrong()], make_ctx(), ListSink(), SimClock(START, "max"))


def test_late_messages_are_allowed_and_keep_both_times():
    sink = run_script((START + timedelta(seconds=30), {"ts": START}))  # happened at 0 s, sent at 30 s
    assert sink.events[0].ts == START
    assert sink.events[0].emit_at == START + timedelta(seconds=30)


def test_events_are_ordered_by_send_time_not_by_when_they_happened():
    # A late report (happened at 0 s, sent at 25 s) goes out after one sent on time at 10 s.
    sink = run_script((START + timedelta(seconds=10), {}), (START + timedelta(seconds=25), {"ts": START}))
    assert [(e.emit_at - START).total_seconds() for e in sink.events] == [10, 25]


def test_source_names_must_be_unique():
    with pytest.raises(SourceError, match="unique"):
        run_sources(
            [TickSource("a", 10, 205000001), TickSource("a", 15, 205000002)],
            make_ctx(),
            ListSink(),
            SimClock(START, "max"),
        )


def test_lag_is_measured_when_sending_is_slow():
    ctx = make_ctx(duration_s=30)
    fake = FakeTime()

    class SlowSink(ListSink):
        def send(self, event):
            fake.t += 20  # every send takes 20 real seconds, far slower than real time
            super().send(event)

    sink = SlowSink()
    stats = run_sources(
        [TickSource("a", 10, 205000001)], ctx, sink, SimClock(ctx.start, 1, now=fake.now, sleep=fake.sleep)
    )
    assert len(sink.events) == 3  # nothing is skipped ...
    # events due at 0, 10, 20 s go out at 0, 20, 40 s: the last one is 20 s late
    assert stats.max_lag_s == pytest.approx(20.0)  # ... the run just reports how far behind it fell


# ---------------------------------------------------------------- actions (feedback loop)


def action_event(run_id: str, decision_id: int = 1) -> ActionEvent:
    return ActionEvent(
        run_id=run_id,
        ts=START,
        decision_id=decision_id,
        contact_id=81,
        action="vhf_hail",
        justification="test",
        mmsi=205000001,
    )


def test_actions_reach_the_sources_and_change_their_next_events():
    ctx = make_ctx()
    inbox = ActionInbox()
    inbox.put(action_event(ctx.run_id))
    source = TickSource("a", 10, 205000001)
    sink = ListSink()
    stats = run_sources([source], ctx, sink, SimClock(START, "max"), inbox)
    assert stats.actions_applied == 1 and len(source.actions) == 1
    lats = [e.lat for e in sink.events]
    assert lats[0] < 51.2  # prepared before the action arrived
    assert all(lat > 51.4 for lat in lats[1:])  # every event after it reflects the action


def test_action_filter_keeps_only_valid_actions_of_this_run():
    inbox = ActionInbox()
    f = ActionFilter("run-a", inbox)
    f.handle(action_event("run-a").to_bytes())
    f.handle(action_event("run-b").to_bytes())
    f.handle(b"{not json")
    f.handle(json.dumps({"action": "sink_it"}).encode())
    assert (f.accepted, f.other_runs, f.invalid) == (1, 1, 2)
    assert [a.run_id for a in inbox.drain()] == ["run-a"]
    assert inbox.drain() == []


def test_action_listener_feeds_the_inbox_from_the_consumer():
    @dataclass
    class Record:
        value: bytes

    class FakeConsumer:
        def __init__(self) -> None:
            self.batches = [
                {"p0": [Record(action_event("run-a").to_bytes()), Record(action_event("run-b").to_bytes())]}
            ]
            self.closed = False

        def poll(self, timeout_ms: int):
            if self.batches:
                return self.batches.pop(0)
            time.sleep(timeout_ms / 1000)
            return {}

        def close(self) -> None:
            self.closed = True

    consumer = FakeConsumer()
    inbox = ActionInbox()
    listener = ActionListener("unused", ActionFilter("run-a", inbox), consumer_factory=lambda _: consumer)
    listener.start()
    deadline = time.monotonic() + 5
    while listener.filter.accepted + listener.filter.other_runs < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    listener.stop()
    assert [a.run_id for a in inbox.drain()] == ["run-a"]
    assert consumer.closed


# ---------------------------------------------------------------- sinks


class FakeFuture:
    def __init__(self) -> None:
        self.errbacks = []

    def add_errback(self, fn) -> None:
        self.errbacks.append(fn)


class FakeProducer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes | None, bytes]] = []
        self.futures: list[FakeFuture] = []
        self.flushed = 0

    def send(self, topic, value=None, key=None):
        self.sent.append((topic, key, value))
        self.futures.append(FakeFuture())
        return self.futures[-1]

    def flush(self, timeout=None) -> None:
        self.flushed += 1

    def close(self) -> None:
        pass


def ais(ctx: RunContext) -> AisPositionEvent:
    return AisPositionEvent(
        event_id=ctx.event_id("t", 0), run_id=ctx.run_id, ts=START, emit_at=START, mmsi=205000123, lat=51.4, lon=3.1
    )


def test_kafka_sink_sends_topic_key_and_json():
    ctx = make_ctx()
    producer = FakeProducer()
    sink = KafkaSink("unused", producer_factory=lambda _: producer)
    event = ais(ctx)
    sink.send(event)
    sink.flush()
    assert producer.sent == [("ais.position", b"205000123", event.to_bytes())]
    assert producer.flushed == 1


def test_kafka_sink_reports_a_failed_delivery():
    producer = FakeProducer()
    sink = KafkaSink("unused", producer_factory=lambda _: producer)
    sink.send(ais(make_ctx()))
    producer.futures[0].errbacks[0](RuntimeError("broker gone"))  # the client reports the failure later
    with pytest.raises(SinkError, match="broker gone"):
        sink.flush()
    with pytest.raises(SinkError):
        sink.send(ais(make_ctx()))  # and nothing more is sent after a gap


def test_kafka_sink_explains_a_missing_broker():
    def no_broker(_):
        raise ConnectionError("no brokers available")

    with pytest.raises(SinkError, match="docker compose up"):
        KafkaSink("127.0.0.1:19092", producer_factory=no_broker)


def test_jsonl_sink_writes_one_readable_line_per_event(tmp_path):
    ctx = make_ctx()
    path = tmp_path / "out" / "events.jsonl"
    sink = JsonlSink(path)
    event = ais(ctx)
    sink.send(event)
    sink.flush()
    sink.close()
    line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert line["topic"] == "ais.position" and line["key"] == "205000123"
    assert AisPositionEvent.model_validate(line["event"]) == event
