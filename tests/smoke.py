"""Ten simulated minutes through the real broker and ingestion service. Run with make smoke."""

import time
import uuid
from collections import Counter
from contextlib import ExitStack
from threading import Event, Timer

import numpy as np
import pyarrow.parquet as pq
import sqlalchemy as sa

from cableguard.common.constants import TOPIC_AIS_POSITION, TOPIC_DAS_WINDOW
from cableguard.common.db import AisPosition, DasWindow, IngestedEvent, IngestRejection, ScenarioRun, get_engine
from cableguard.common.events import parse_event
from cableguard.etl.dataset import ProcessedDataset
from cableguard.ingestion.consumer import consume, create_consumer
from cableguard.simulator import __main__ as simulator
from cableguard.simulator.config import load_config
from cableguard.simulator.ids import event_fingerprint
from cableguard.simulator.sinks import KafkaSink
from cableguard.simulator.sources import RunContext


def _counts(conn, run_id):
    return {
        model.__tablename__: conn.scalar(sa.select(sa.func.count()).select_from(model).where(model.run_id == run_id))
        for model in (DasWindow, AisPosition, IngestedEvent)
    }


def _publish_and_ingest(scenario, run_id, root, monkeypatch):
    broker = load_config(scenario).broker.bootstrap_servers
    with ExitStack() as stack:
        app = get_engine("app")
        stack.callback(app.dispose)
        consumer = create_consumer(broker, group_id=f"ingestion-{run_id}")
        stack.callback(consumer.close, autocommit=False)
        rejected = KafkaSink(broker)
        stack.callback(rejected.close)

        # A fresh group starts at the earliest offset. Skip historical traffic before publishing.
        deadline = time.monotonic() + 15
        while len(consumer.assignment()) < 4 and time.monotonic() < deadline:
            consumer.poll(timeout_ms=200)
        partitions = consumer.assignment()
        assert len(partitions) == 4, f"expected four input partitions, assigned {partitions}"
        starts = consumer.end_offsets(partitions)
        for partition, offset in starts.items():
            consumer.seek(partition, offset)

        assert simulator.main([str(scenario), "--run-id", run_id]) == 0
        ends = consumer.end_offsets(partitions)
        targets = {tp: end for tp, end in ends.items() if end > starts[tp]}
        assert {tp.topic for tp in targets} == {TOPIC_DAS_WINDOW, TOPIC_AIS_POSITION}, targets

        # Only count acknowledged commits. A poll can advance positions before storage succeeds.
        committed = starts.copy()
        stop = Event()
        commit = consumer.commit

        def track_commit(offsets):
            commit(offsets)
            committed.update({tp: value.offset for tp, value in offsets.items()})
            if all(committed[tp] >= end for tp, end in targets.items()):
                stop.set()

        monkeypatch.setattr(consumer, "commit", track_commit)
        timeout = Timer(60, stop.set)
        timeout.start()
        try:
            consume(consumer, app, root, rejected, stop)
        finally:
            timeout.cancel()
        outstanding = {tp: end - committed[tp] for tp, end in targets.items() if committed[tp] < end}
        if outstanding:
            with app.connect() as conn:
                raise AssertionError(
                    f"ingestion timed out, outstanding offsets {outstanding}, rows {_counts(conn, run_id)}"
                )


def _verify_database(conn, run_id, expected, root, dataset, windows):
    assert conn.scalar(sa.select(ScenarioRun.ended_at).where(ScenarioRun.run_id == run_id)) is not None
    assert conn.scalar(sa.select(sa.func.count()).select_from(IngestRejection)) == 0
    counts = _counts(conn, run_id)
    print(f"Run {run_id} stored {counts}")
    expected_ids = {event.event_id: event for event in expected}
    assert len(expected_ids) == len(expected)
    assert counts["ingested_events"] == len(expected)
    for model, topic in ((DasWindow, TOPIC_DAS_WINDOW), (AisPosition, TOPIC_AIS_POSITION)):
        ids = set(conn.scalars(sa.select(model.event_id).where(model.run_id == run_id)))
        assert ids == {event.event_id for event in expected if event.TOPIC == topic}
        assert ids and len(ids) == counts[model.__tablename__]

    das_rows = conn.execute(
        sa.select(DasWindow.__table__).where(DasWindow.run_id == run_id).order_by(DasWindow.ts)
    ).all()
    assert [(row.ts, row.das_sample_idx) for row in das_rows] == list(
        windows[["ts", "das_sample_idx"]].itertuples(index=False, name=None)
    )
    locators = {row.event_id: (row.parquet_path, row.parquet_row) for row in das_rows}
    samples = {row.das_sample_idx: row for row in windows.itertuples(index=False)}
    features = dataset.day(windows.day.iloc[0])
    batches = {}
    registry = conn.execute(sa.select(IngestedEvent.__table__).where(IngestedEvent.run_id == run_id)).all()
    assert {row.event_id for row in registry} == expected_ids.keys()
    for row in registry:
        if row.parquet_path not in batches:
            batches[row.parquet_path] = pq.read_table(root / row.parquet_path, columns=["raw"])["raw"]
        batch = batches[row.parquet_path]
        assert 0 <= row.parquet_row < len(batch)
        event = parse_event(row.topic, batch[row.parquet_row].as_py())
        assert event_fingerprint(event) == event_fingerprint(expected_ids[row.event_id])
        assert row.ts == event.ts
        if row.topic == TOPIC_DAS_WINDOW:
            assert locators[row.event_id] == (row.parquet_path, row.parquet_row)
            sample = samples[event.das_sample_idx]
            np.testing.assert_array_equal(event.features_array(), features[sample.row])


def _smoke(smoke_db, smoke_scenario, dry_run, smoke_root, monkeypatch):
    _, owner = smoke_db
    run_id = f"smoke-{uuid.uuid4().hex}"
    ctx = RunContext.from_config(load_config(smoke_scenario))
    dataset = ProcessedDataset()
    windows = dataset.windows
    windows = windows[(windows.ts >= ctx.start) & (windows.ts < ctx.end)]
    expected = list(dry_run("--run-id", run_id))
    counts = Counter(event.TOPIC for event in expected)
    assert counts[TOPIC_DAS_WINDOW] == len(windows) and counts[TOPIC_AIS_POSITION] > 0
    _publish_and_ingest(smoke_scenario, run_id, smoke_root, monkeypatch)
    with owner.connect() as conn:
        _verify_database(conn, run_id, expected, smoke_root, dataset, windows)
    return windows


def test_fixture(smoke_db, smoke_data, smoke_scenario, dry_run, smoke_root, monkeypatch):
    windows = _smoke(smoke_db, smoke_scenario, dry_run, smoke_root, monkeypatch)
    assert len(windows) == 60


def test_real(smoke_db, smoke_scenario, dry_run, smoke_root, monkeypatch):
    windows = _smoke(smoke_db, smoke_scenario, dry_run, smoke_root, monkeypatch)
    assert len(windows) == 59
    assert (windows.ts.diff().dt.total_seconds() == 20).sum() == 1
