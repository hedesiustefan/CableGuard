"""Ingestion validation, deduplication and recovery with a temporary archive."""

import json
import os
import socket
import time
import uuid
from datetime import UTC, datetime, timedelta
from threading import Event, Timer
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa
from kafka import KafkaConsumer, KafkaProducer
from kafka.structs import TopicPartition

from cableguard.common.db import AisPosition, DasWindow, IngestedEvent, IngestRejection, ScenarioRun, Vessel, get_engine
from cableguard.common.events import AisPositionEvent, DasWindowEvent, RejectedEvent, parse_event
from cableguard.ingestion import archive
from cableguard.ingestion.consumer import consume, create_consumer
from cableguard.ingestion.storage import store_batch
from cableguard.ingestion.validation import validate
from cableguard.simulator.sinks import KafkaSink

TS = datetime(2023, 6, 19, 14, 0, tzinfo=UTC)


def ais(run_id, **changes):
    fields = dict(run_id=run_id, ts=TS, emit_at=TS, mmsi=205000123, lat=51.4, lon=3.1)
    return AisPositionEvent(**(fields | changes))


def das(run_id, **changes):
    fields = dict(run_id=run_id, ts=TS, emit_at=TS, das_sample_idx=42, features=np.full((247, 100), -14.0))
    return DasWindowEvent.from_array(**(fields | changes))


@pytest.fixture
def app(migrated):
    engine = get_engine("app")
    try:
        yield engine
    finally:
        engine.dispose()


def register(engine):
    run_id = uuid.uuid4().hex
    with engine.begin() as conn:
        conn.execute(sa.insert(ScenarioRun).values(run_id=run_id, policy="rules"))
    return run_id


@pytest.mark.parametrize("raw", [b"broken", b"\xff", b'{"lat":NaN}', b'{"lat":"\\u0000"}', b"[]"])
def test_unreadable_payloads_are_rejected_as_text(raw):
    event = validate("ais.position", 1, 2, raw)
    assert isinstance(event, RejectedEvent)
    assert event.payload is None and event.raw == raw.decode(errors="replace")
    assert parse_event("ingest.rejected", event.to_bytes()) == event


def test_invalid_object_preserves_payload_and_readable_id():
    event = das("test")
    payload = json.loads(event.to_bytes()) | {"features": "bad" * 10000}
    rejected = validate("das.window", 0, 3, json.dumps(payload).encode())
    assert rejected.source_event_id == event.event_id and rejected.payload == payload
    assert "features" in rejected.reason and len(rejected.reason) <= 256
    payload["event_id"] = "invalid"
    assert validate("das.window", 0, 4, json.dumps(payload).encode()).payload == payload
    del payload["event_id"]
    assert isinstance(
        validate("ais.position", 0, 5, ais("test").model_dump_json(exclude={"event_id"}).encode()), RejectedEvent
    )


def test_deduplication_across_topics_timestamps_and_runs(app, tmp_path):
    run, other = register(app), register(app)
    first = das(run)
    second = das(other)
    raw = json.dumps(json.loads(second.to_bytes()), indent=2).encode()
    result = store_batch(
        app,
        tmp_path,
        "das.window",
        0,
        [(1, first.to_bytes()), (2, first.to_bytes()), (3, das(run).to_bytes()), (4, raw)],
    )
    assert (result.accepted, result.duplicates) == (2, 2)
    later = TS + timedelta(seconds=10)
    report = ais(run)
    reports = [
        ais(run, event_id=first.event_id, ts=later, emit_at=later),
        report,
        ais(run, event_id=report.event_id, ts=later, emit_at=later),
        ais(run),
        ais(other),
    ]
    result = store_batch(app, tmp_path, "ais.position", 1, [(i, e.to_bytes()) for i, e in enumerate(reports)])
    assert (result.accepted, result.duplicates) == (2, 3)
    with app.connect() as conn:
        rows = conn.execute(sa.select(IngestedEvent.__table__).where(IngestedEvent.run_id.in_([run, other]))).all()
        assert len(rows) == 4
        assert len(conn.execute(sa.select(AisPosition).where(AisPosition.run_id.in_([run, other]))).all()) == 2
        locator = conn.execute(
            sa.select(DasWindow.parquet_path, DasWindow.parquet_row).where(DasWindow.event_id == second.event_id)
        ).one()
    assert locator.parquet_row == 1
    assert archive.read_message(tmp_path / locator.parquet_path, locator.parquet_row) == raw
    assert pq.read_table(tmp_path / locator.parquet_path)["offset"].to_pylist() == [1, 4]
    for row in rows:
        assert (
            parse_event(row.topic, archive.read_message(tmp_path / row.parquet_path, row.parquet_row)).event_id
            == row.event_id
        )
    assert len(list(tmp_path.rglob("*.parquet"))) == 2


def test_late_boundary_and_out_of_order_vessel_metadata(app, tmp_path):
    run = register(app)
    newer = TS + timedelta(seconds=30)
    late = newer + timedelta(seconds=1)
    reports = [
        ais(run, ts=newer, emit_at=newer, ship_type="Cargo", length=120),
        ais(run, emit_at=TS + timedelta(seconds=60), ship_type="Old", beam=20),
        ais(run, ts=late, emit_at=late + timedelta(seconds=60, microseconds=1), ship_type="Late"),
    ]
    result = store_batch(app, tmp_path, "ais.position", 1, [(i, e.to_bytes()) for i, e in enumerate(reports)])
    assert (result.accepted, result.late) == (3, 1)
    assert result.progress[run] == reports[-1].emit_at
    with app.connect() as conn:
        flags = conn.scalars(
            sa.select(AisPosition.late).where(AisPosition.run_id == run).order_by(AisPosition.ts)
        ).all()
        vessel = conn.execute(sa.select(Vessel.__table__).where(Vessel.mmsi == reports[0].mmsi)).one()
    assert flags == [False, False, True]
    assert (vessel.first_seen, vessel.last_seen, vessel.ship_type, vessel.length, vessel.beam) == (
        TS,
        newer,
        "Cargo",
        120,
        20,
    )


def test_late_das_is_archived_for_replay(app, tmp_path):
    run = register(app)
    window = das(run, emit_at=TS + timedelta(seconds=61))
    result = store_batch(app, tmp_path, "das.window", 0, [(5, window.to_bytes())])
    assert result.late == result.accepted == 1
    with app.connect() as conn:
        row = conn.execute(sa.select(DasWindow.__table__).where(DasWindow.run_id == run)).one()
    assert row.late
    assert archive.read_message(tmp_path / row.parquet_path, row.parquet_row) == window.to_bytes()


def test_rejections_never_enter_main_tables_or_archive(app, tmp_path):
    run = register(app)
    invalid = json.dumps(json.loads(das(run).to_bytes()) | {"features": "invalid"}).encode()
    records = [(10, invalid), (11, b"broken"), (12, das("missing").to_bytes())]
    result = store_batch(app, tmp_path, "das.window", 0, records)
    assert len(result.rejected) == 3 and result.accepted == 0
    assert not list(tmp_path.rglob("*.parquet"))
    with app.connect() as conn:
        assert not conn.execute(sa.select(DasWindow).where(DasWindow.run_id == run)).all()
        rows = conn.execute(
            sa.select(IngestRejection.__table__).where(
                IngestRejection.rejection_id.in_([event.event_id for event in result.rejected])
            )
        ).all()
    assert len(rows) == 3 and all(row.reason for row in rows)
    assert sum(row.payload is None for row in rows) == 1


def test_failed_archive_and_publication_leave_offsets_uncommitted(app, tmp_path, monkeypatch):
    run = register(app)
    consumer = Mock()
    partition = TopicPartition("ais.position", 2)
    consumer.poll.return_value = {
        partition: [SimpleNamespace(offset=80, value=ais(run).to_bytes()), SimpleNamespace(offset=81, value=b"bad")]
    }
    consumer.highwater.return_value = 90
    sink = Mock()
    stop = Event()
    with monkeypatch.context() as patch:
        patch.setattr(archive, "write_batch", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            consume(consumer, app, tmp_path, sink, stop)
    consumer.commit.assert_not_called()
    with app.connect() as conn:
        assert not conn.execute(sa.select(IngestedEvent).where(IngestedEvent.run_id == run)).all()
    sink.flush.side_effect = OSError("publish failed")
    with pytest.raises(OSError, match="publish failed"):
        consume(consumer, app, tmp_path, sink, stop)
    consumer.commit.assert_not_called()
    sink.flush.side_effect = None
    consumer.commit.side_effect = lambda offsets: stop.set()
    consume(consumer, app, tmp_path, sink, stop)
    assert consumer.commit.call_args.args[0][partition].offset == 82
    first, retry = [call.args[0] for call in sink.send.call_args_list]
    assert first.event_id == retry.event_id
    assert len(list(tmp_path.rglob("*.parquet"))) == 1
    with app.connect() as conn:
        assert (
            len(conn.execute(sa.select(IngestRejection).where(IngestRejection.rejection_id == first.event_id)).all())
            == 1
        )
        assert len(conn.execute(sa.select(AisPosition).where(AisPosition.run_id == run)).all()) == 1


def test_redpanda_ingestion(app, tmp_path, monkeypatch):
    port = int(os.getenv("REDPANDA_KAFKA_PORT", "19092"))
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass
    except OSError:
        pytest.skip("Redpanda is not running")
    broker = f"127.0.0.1:{port}"
    run = register(app)
    consumer = create_consumer(broker, f"ingest-test-{run}")
    producer = KafkaProducer(bootstrap_servers=broker)
    rejected = KafkaSink(broker)
    reader = KafkaConsumer(bootstrap_servers=broker, group_id=None)
    stop = Event()
    timeout = Timer(20, stop.set)
    try:
        # Skip old test messages without touching the service's consumer group.
        deadline = time.monotonic() + 15
        while len(consumer.assignment()) < 4 and time.monotonic() < deadline:
            consumer.poll(timeout_ms=200)
        assert len(consumer.assignment()) == 4
        consumer.seek_to_end()
        for partition in consumer.assignment():
            consumer.position(partition)
        rejection_topic = TopicPartition("ingest.rejected", 0)
        reader.assign([rejection_topic])
        reader.seek_to_end()
        reader.position(rejection_topic)

        report, window = ais(run), das(run)
        for event in (report, report, window, window):
            producer.send(event.TOPIC, value=event.to_bytes(), key=event.key())
        invalid = json.dumps(json.loads(report.to_bytes()) | {"lat": 100}).encode()
        bad = producer.send(report.TOPIC, value=invalid, key=report.key()).get(timeout=10)
        producer.flush()
        ends = consumer.end_offsets(consumer.assignment())
        committed = {}
        commit = consumer.commit

        def finish_when_caught_up(offsets):
            commit(offsets)
            committed.update({tp: offset.offset for tp, offset in offsets.items()})
            if committed.get(TopicPartition("das.window", 0)) == ends[TopicPartition("das.window", 0)] and (
                committed.get(TopicPartition(bad.topic, bad.partition)) == bad.offset + 1
            ):
                stop.set()

        monkeypatch.setattr(consumer, "commit", finish_when_caught_up)
        timeout.start()
        consume(consumer, app, tmp_path, rejected, stop)
        assert committed.get(TopicPartition(bad.topic, bad.partition)) == bad.offset + 1
        messages = reader.poll(timeout_ms=3000).get(rejection_topic, [])
        events = [parse_event(record.topic, record.value) for record in messages]
        assert any(event.source_event_id == report.event_id and event.payload["lat"] == 100 for event in events)
        with app.connect() as conn:
            assert conn.scalars(sa.select(AisPosition.event_id).where(AisPosition.run_id == run)).all() == [
                report.event_id
            ]
            assert conn.scalars(sa.select(DasWindow.event_id).where(DasWindow.run_id == run)).all() == [window.event_id]
            assert (
                conn.scalar(sa.select(IngestRejection.event_id).where(IngestRejection.event_id == report.event_id))
                == report.event_id
            )
    finally:
        timeout.cancel()
        consumer.close(autocommit=False)
        producer.close()
        rejected.close()
        reader.close()
