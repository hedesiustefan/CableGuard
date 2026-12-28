"""The simulator against a real Redpanda (issue #10). Skipped when none is running, including in CI.

docker compose up -d --wait redpanda
uv run pytest tests/test_simulator_redpanda.py -v
"""

from __future__ import annotations

import os
import socket
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from cableguard.common.constants import TOPIC_ACTIONS, TOPIC_AIS_POSITION
from cableguard.common.events import ActionEvent, AisPositionEvent, parse_event
from cableguard.simulator.actions import ActionFilter, ActionInbox, ActionListener
from cableguard.simulator.sinks import KafkaSink

# 127.0.0.1, not localhost: see "Connecting to Redpanda" in docs/simulator.md.
BROKER = f"127.0.0.1:{os.getenv('REDPANDA_KAFKA_PORT', '19092')}"
START = datetime(2023, 6, 19, 14, 0, tzinfo=UTC)


def _broker_reachable() -> bool:
    # A plain TCP check takes milliseconds; the Kafka client would wait 30 s before giving up.
    host, port = BROKER.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _broker_reachable(), reason=f"no Redpanda at {BROKER} (docker compose up -d --wait redpanda)"
)


def test_events_arrive_on_their_topic_in_order():
    from kafka import KafkaConsumer, TopicPartition

    run_id = f"test-{uuid.uuid4().hex[:8]}"  # unique, so events of earlier test runs are ignored
    sent = [
        AisPositionEvent(
            run_id=run_id,
            ts=START + timedelta(seconds=i),
            emit_at=START + timedelta(seconds=i),
            mmsi=205000123,
            lat=51.0 + i / 100,
            lon=3.1,
        )
        for i in range(5)
    ]
    consumer = KafkaConsumer(bootstrap_servers=BROKER, group_id=None)
    received: list[AisPositionEvent] = []
    deadline = time.monotonic() + 20
    try:
        # Older ingestion tests deliberately publish invalid records to the same topic.
        partitions = [TopicPartition(TOPIC_AIS_POSITION, p) for p in consumer.partitions_for_topic(TOPIC_AIS_POSITION)]
        consumer.assign(partitions)
        for partition, offset in consumer.end_offsets(partitions).items():
            consumer.seek(partition, offset)
        sink = KafkaSink(BROKER)
        try:
            for event in sent:
                sink.send(event)
            sink.flush()
        finally:
            sink.close()
        while len(received) < len(sent) and time.monotonic() < deadline:
            for records in consumer.poll(timeout_ms=500).values():
                for record in records:
                    event = parse_event(TOPIC_AIS_POSITION, record.value)
                    if event.run_id == run_id:
                        assert record.key == b"205000123"
                        received.append(event)
    finally:
        consumer.close()
    assert received == sent  # same events, same order (one vessel = one partition)


def test_the_listener_receives_actions_for_its_run_only():
    from kafka import KafkaProducer

    run_id = f"test-{uuid.uuid4().hex[:8]}"
    inbox = ActionInbox()
    listener = ActionListener(BROKER, ActionFilter(run_id, inbox))
    listener.start()
    time.sleep(2)  # let the consumer find the end of the topic before publishing

    producer = KafkaProducer(bootstrap_servers=BROKER)
    for rid, decision in [("another-run", 1), (run_id, 2)]:
        action = ActionEvent(
            run_id=rid,
            ts=START,
            decision_id=decision,
            contact_id=81,
            action="vhf_hail",
            justification="test",
            mmsi=205000123,
        )
        producer.send(TOPIC_ACTIONS, value=action.to_bytes(), key=action.key())
    producer.flush()
    producer.close()

    deadline = time.monotonic() + 20
    while listener.filter.accepted < 1 and time.monotonic() < deadline:
        time.sleep(0.1)
    listener.stop()
    assert [a.decision_id for a in inbox.drain()] == [2]
