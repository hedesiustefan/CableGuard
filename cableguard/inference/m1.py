"""Score committed, on-time DAS windows with the active M1 model."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import numpy as np
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from cableguard import registry
from cableguard.common.db import DasWindow, M1Output
from cableguard.common.events import DasWindowEvent
from cableguard.inference import bundle
from cableguard.inference.features import channel_mean
from cableguard.ingestion import archive

log = logging.getLogger(__name__)
MODEL_NAME = bundle.NAME
RELOAD_EVERY_S = 5.0
POLL_INTERVAL_S = 0.1
BATCH_SIZE = 64
NEAR_CLASS = 0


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


def channel_span(attention: np.ndarray) -> tuple[int, int]:
    """Shortest inclusive physical span carrying at least half the attention. Break ties to the left."""
    cumulative = np.r_[0.0, np.cumsum(attention, dtype=np.float64)]
    ends = np.searchsorted(cumulative, cumulative[:-1] + cumulative[-1] / 2)
    starts = np.flatnonzero(ends < len(cumulative))
    right = bundle.CHANNELS[ends[starts] - 1]
    left = bundle.CHANNELS[starts]
    shortest = np.argmin(right - left)
    return int(left[shortest]), int(right[shortest])


def pending_windows():
    written = sa.exists().where(
        M1Output.run_id == DasWindow.run_id,
        M1Output.ts == DasWindow.ts,
        M1Output.das_sample_idx == DasWindow.das_sample_idx,
    )
    return sa.select(DasWindow.__table__).where(DasWindow.late.is_(False), ~written)


def _supported(model: registry.Loaded):
    if model.name != bundle.NAME:
        return sa.true()
    ranges = []
    for day in model.models:
        start = datetime.fromisoformat(day).replace(tzinfo=UTC)
        ranges.append(sa.and_(DasWindow.ts >= start, DasWindow.ts < start + timedelta(days=1)))
    return sa.or_(*ranges)


def report_skipped(engine: sa.Engine, model: registry.Loaded) -> None:
    """Surface old rows and unsupported dates without letting them block current work."""
    missing = sa.or_(DasWindow.parquet_path.is_(None), DasWindow.parquet_row.is_(None))
    with engine.connect() as conn:
        count = conn.scalar(pending_windows().where(missing).with_only_columns(sa.func.count()))
        if count:
            log.warning("Skipping %d historical windows without complete archive locators", count)
        unsupported = pending_windows().where(~missing, ~_supported(model))
        day = sa.cast(sa.func.timezone("UTC", DasWindow.ts), sa.Date)
        for date, count in conn.execute(unsupported.with_only_columns(day, sa.func.count()).group_by(day)):
            log.error("No held-out M1 model for %s, skipping %d windows", date, count)


def _read_windows(root: Path, rows: list) -> list[DasWindowEvent]:
    batches = defaultdict(list)
    for row in rows:
        batches[row.parquet_path].append(row)
    events = []
    for path, batch in batches.items():
        messages = archive.read_messages(root / path, [row.parquet_row for row in batch])
        for row, raw in zip(batch, messages, strict=True):
            event = DasWindowEvent.from_bytes(raw)
            if (event.event_id, event.run_id, event.ts, event.das_sample_idx) != (
                row.event_id,
                row.run_id,
                row.ts,
                row.das_sample_idx,
            ):
                raise ValueError(f"Archive locator mismatch for {row.event_id}")
            events.append(event)
    return events


def _predictions(model: registry.Loaded, events: list[DasWindowEvent]) -> dict:
    if model.name != bundle.NAME:
        probabilities, distances = predict(model, features(events))
        return {
            event.event_id: {"vessel_prob": float(prob), "distance_m": None if np.isnan(distance) else float(distance)}
            for event, prob, distance in zip(events, probabilities, distances, strict=True)
        }
    groups = defaultdict(list)
    for event in events:
        groups[event.ts.astimezone(UTC).date()].append(event)
    results = {}
    for batch in groups.values():
        pair = bundle.for_timestamp(model.models, batch[0].ts)
        output = pair.predict(np.stack([event.features_array() for event in batch]))
        for i, event in enumerate(batch):
            start, end = channel_span(output.attention[i])
            results[event.event_id] = {
                "vessel_prob": float(output.vessel_prob[i]),
                "distance_m": float(output.distance_m[i]),
                "position_m": float(output.position_m[i]),
                "channel_start": start,
                "channel_end": end,
                "anomaly_score": float(output.anomaly_score[i]),
            }
    return results


def score_batch(engine: sa.Engine, model: registry.Loaded, root: Path) -> int:
    """Use committed locators as the queue. An unsuccessful write leaves all rows eligible for retry."""
    query = (
        pending_windows()
        .where(DasWindow.parquet_path.is_not(None), DasWindow.parquet_row.is_not(None), _supported(model))
        .order_by(DasWindow.received_at, DasWindow.ts, DasWindow.run_id, DasWindow.das_sample_idx)
        .limit(BATCH_SIZE)
    )
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    if not rows:
        return 0
    predictions = _predictions(model, _read_windows(root, rows))
    values = []
    for row in rows:
        latency = None
        if row.broker_timestamp_ms is not None:
            now_ms = sa.extract("epoch", sa.func.clock_timestamp()) * 1000
            sent_ms = sa.literal(row.broker_timestamp_ms, type_=sa.BigInteger)
            latency = sa.func.greatest(0, now_ms - sent_ms)
        values.append(
            {
                "run_id": row.run_id,
                "ts": row.ts,
                "das_sample_idx": row.das_sample_idx,
                "model_id": model.model_id,
                "latency_ms": latency,
                **predictions[row.event_id],
            }
        )
    statement = insert(M1Output).values(values).on_conflict_do_nothing().returning(M1Output.latency_ms)
    with engine.begin() as conn:
        latencies = conn.scalars(statement).all()
    measured = [ms for ms in latencies if ms is not None]
    if measured:
        log.info(
            "model=%s windows=%d latency_ms_p50=%.0f latency_ms_p95=%.0f latency_ms_max=%.0f",
            model.version,
            len(latencies),
            np.median(measured),
            np.percentile(measured, 95),
            max(measured),
        )
    return len(latencies)


def consume(engine: sa.Engine, model: ActiveModel, root: Path, stop: Event) -> None:
    checked = None
    while not stop.is_set():
        try:
            loaded = model.get()
            if checked != loaded.model_id:
                report_skipped(engine, loaded)
                checked = loaded.model_id
            if not score_batch(engine, loaded, root):
                stop.wait(POLL_INTERVAL_S)
        except (sa.exc.OperationalError, sa.exc.TimeoutError, OSError) as exc:
            log.warning("M1 batch unavailable, retrying pending windows: %s", exc)
            stop.wait(1)
