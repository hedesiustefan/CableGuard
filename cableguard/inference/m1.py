"""Score DAS windows with the active M1 model and store the results in m1_outputs."""

import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

import numpy as np
import sqlalchemy as sa
from kafka import KafkaConsumer
from kafka.structs import OffsetAndMetadata
from sqlalchemy.dialects.postgresql import insert

from cableguard import registry
from cableguard.common.constants import TOPIC_DAS_WINDOW
from cableguard.common.db import M1Output, ScenarioRun
from cableguard.common.events import DasWindowEvent, RejectedEvent
from cableguard.inference.features import channel_mean
from cableguard.ingestion.storage import MAX_LATENESS
from cableguard.ingestion.validation import validate

log = logging.getLogger(__name__)
GROUP_ID = "cableguard-m1"
MODEL_NAME = "m1_xgb"
RELOAD_EVERY_S = 5.0
NEAR_CLASS = 0


def create_consumer(broker: str, group_id: str = GROUP_ID) -> KafkaConsumer:
    return KafkaConsumer(
        TOPIC_DAS_WINDOW,
        bootstrap_servers=broker,
        group_id=group_id,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_records=64,
        client_id="cableguard-m1",
    )


class ActiveModel:
    """The active registry version; a newly activated one is loaded in the background, then swapped in."""

    def __init__(
        self,
        engine: sa.Engine,
        name: str = MODEL_NAME,
        root: Path | None = None,
        every_s: float = RELOAD_EVERY_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.engine, self.name, self.root, self.every_s, self.clock = engine, name, root, every_s, clock
        self.current = registry.load_active(engine, name, root)
        self.checked = clock()
        self.pending: Future | None = None
        self._loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m1-reload")
        log.info("loaded %s %s (model_id %d)", name, self.current.version, self.current.model_id)

    def get(self) -> registry.Loaded:
        if self.pending is not None and self.pending.done():
            try:
                self.current = self.pending.result()
                log.info("switched %s to %s (model_id %d)", self.name, self.current.version, self.current.model_id)
            except (sa.exc.SQLAlchemyError, LookupError, ValueError, OSError) as e:
                log.error("reload of %s failed, keeping %s: %s", self.name, self.current.version, e)
            self.pending = None
        if self.pending is None and self.clock() - self.checked >= self.every_s:
            self.checked = self.clock()
            try:
                model_id = registry.active_id(self.engine, self.name)
            except sa.exc.SQLAlchemyError as e:
                log.error("cannot check the active %s: %s", self.name, e)
                return self.current
            if model_id is None:
                log.warning("no active %s; keeping %s", self.name, self.current.version)
            elif model_id != self.current.model_id:
                self.pending = self._loader.submit(registry.load_active, self.engine, self.name, self.root)
        return self.current

    def close(self) -> None:
        self._loader.shutdown(wait=False, cancel_futures=True)


def features(events: list[DasWindowEvent]) -> np.ndarray:
    return channel_mean(np.stack([event.features_array() for event in events]))


def predict(model: registry.Loaded, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classifier, regressor = model.models["classifier"], model.models["regressor"]
    column = list(classifier.classes_).index(NEAR_CLASS)
    vessel_prob = classifier.predict_proba(x)[:, column]
    distance = np.where(vessel_prob >= 0.5, regressor.predict(x), np.nan)
    return vessel_prob, distance


@dataclass
class BatchStats:
    scored: int = 0
    rejected: int = 0
    late: int = 0
    unknown_run: int = 0
    latencies_ms: list[float] = field(default_factory=list)


def score_batch(
    engine: sa.Engine,
    model: registry.Loaded,
    partition: int,
    records: list[tuple[int, bytes, int]],
    now_ms: Callable[[], float] = lambda: time.time() * 1000,
) -> BatchStats:
    """records: (offset, value, broker timestamp in ms). Replays are idempotent per (run, ts, sample)."""
    stats = BatchStats()
    events, sent = [], []
    for offset, raw, timestamp_ms in records:
        event = validate(TOPIC_DAS_WINDOW, partition, offset, raw)
        if isinstance(event, RejectedEvent):
            stats.rejected += 1
        elif event.emit_at - event.ts > MAX_LATENESS:
            stats.late += 1
        else:
            events.append(event)
            sent.append(timestamp_ms)
    if not events:
        return stats
    with engine.begin() as conn:
        runs = {event.run_id for event in events}
        known = set(conn.scalars(sa.select(ScenarioRun.run_id).where(ScenarioRun.run_id.in_(runs))))
        keep = [i for i, event in enumerate(events) if event.run_id in known]
        stats.unknown_run = len(events) - len(keep)
        if not keep:
            return stats
        events, sent = [events[i] for i in keep], [sent[i] for i in keep]
        vessel_prob, distance = predict(model, features(events))
        done = now_ms()
        rows = []
        for event, sent_ms, prob, dist in zip(events, sent, vessel_prob, distance, strict=True):
            latency = max(0.0, done - sent_ms)
            stats.latencies_ms.append(latency)
            rows.append(
                {
                    "run_id": event.run_id,
                    "ts": event.ts,
                    "das_sample_idx": event.das_sample_idx,
                    "vessel_prob": float(prob),
                    "distance_m": None if np.isnan(dist) else float(dist),
                    "model_id": model.model_id,
                    "latency_ms": latency,
                }
            )
        conn.execute(insert(M1Output).values(rows).on_conflict_do_nothing())
    stats.scored = len(rows)
    return stats


def consume(consumer: KafkaConsumer, engine: sa.Engine, model: ActiveModel, stop: Event) -> None:
    """Commit an offset only after its outputs are stored; a failed batch is retried from the last commit."""
    while not stop.is_set():
        batches = consumer.poll(timeout_ms=500)
        for partition, records in batches.items():
            if stop.is_set():
                return
            if not records:
                continue
            started = time.monotonic()
            loaded = model.get()
            stats = score_batch(
                engine, loaded, partition.partition, [(r.offset, r.value or b"", r.timestamp) for r in records]
            )
            next_offset = records[-1].offset + 1
            consumer.commit({partition: OffsetAndMetadata(next_offset, "", -1)})
            highwater = consumer.highwater(partition)
            lag = max(0, highwater - next_offset) if highwater is not None else None
            latency = np.array(stats.latencies_ms) if stats.latencies_ms else np.array([np.nan])
            log.info(
                "model=%s windows=%d windows/s=%.1f latency_ms_p50=%.0f latency_ms_p95=%.0f latency_ms_max=%.0f "
                "lag_offsets=%s late=%d rejected=%d unknown_run=%d",
                loaded.version,
                stats.scored,
                len(records) / max(time.monotonic() - started, 1e-6),
                np.median(latency),
                np.percentile(latency, 95),
                latency.max(),
                lag,
                stats.late,
                stats.rejected,
                stats.unknown_run,
            )
