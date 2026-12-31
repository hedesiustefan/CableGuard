"""Consume partition batches and acknowledge them only after all destinations succeed."""

import logging
import time
from pathlib import Path
from threading import Event

import sqlalchemy as sa
from kafka import KafkaConsumer
from kafka.structs import OffsetAndMetadata

from cableguard.common.constants import TOPIC_AIS_POSITION, TOPIC_DAS_WINDOW
from cableguard.ingestion.storage import store_batch
from cableguard.simulator.sinks import Sink

log = logging.getLogger(__name__)
GROUP_ID = "cableguard-ingestion"


def create_consumer(broker: str, group_id: str = GROUP_ID) -> KafkaConsumer:
    return KafkaConsumer(
        TOPIC_DAS_WINDOW,
        TOPIC_AIS_POSITION,
        bootstrap_servers=broker,
        group_id=group_id,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_records=128,
        client_id="cableguard-ingestion",
    )


def consume(consumer: KafkaConsumer, engine: sa.Engine, root: Path, rejected: Sink, stop: Event) -> None:
    """Finish the current batch on shutdown. A failed batch must be replayed from its last commit."""
    progress = {}
    while not stop.is_set():
        started = time.monotonic()
        batches = consumer.poll(timeout_ms=500)
        for partition, records in batches.items():
            if stop.is_set():
                return
            if not records:
                continue
            result = store_batch(
                engine,
                root,
                partition.topic,
                partition.partition,
                [(r.offset, r.value or b"") for r in records],
                broker_timestamps={r.offset: r.timestamp for r in records}
                if partition.topic == TOPIC_DAS_WINDOW
                else None,
            )
            for event in result.rejected:
                rejected.send(event)
            if result.rejected:
                rejected.flush()
            next_offset = records[-1].offset + 1
            consumer.commit({partition: OffsetAndMetadata(next_offset, "", -1)})
            highwater = consumer.highwater(partition)
            lag = max(0, highwater - next_offset) if highwater is not None else None
            for run_id, emit_at in result.progress.items():
                progress[run_id] = max(progress.get(run_id, emit_at), emit_at)
                log.debug("run=%s simulated_progress=%s", run_id, progress[run_id])
            log.info(
                "topic=%s partition=%d events/s=%.1f lag_offsets=%s accepted=%d duplicates=%d late=%d "
                "rejected=%d max_lateness_s=%.3f",
                partition.topic,
                partition.partition,
                len(records) / max(time.monotonic() - started, 1e-6),
                lag,
                result.accepted,
                result.duplicates,
                result.late,
                len(result.rejected),
                result.max_lateness_s,
            )
            started = time.monotonic()
