"""Commit a partition batch and its archive references together."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from cableguard.common.db import AisPosition, DasWindow, IngestedEvent, IngestRejection, ScenarioRun, Vessel
from cableguard.common.events import AisPositionEvent, DasWindowEvent, RejectedEvent
from cableguard.ingestion import archive
from cableguard.ingestion.validation import rejection, validate

MAX_LATENESS = timedelta(seconds=60)


@dataclass
class BatchResult:
    accepted: int = 0
    duplicates: int = 0
    late: int = 0
    rejected: list[RejectedEvent] = field(default_factory=list)
    progress: dict[str, datetime] = field(default_factory=dict)
    max_lateness_s: float = 0


def _update_vessel(conn: sa.Connection, event: AisPositionEvent) -> None:
    """Keep the first and last observations, preferring newer non-null details."""
    statement = insert(Vessel).values(
        mmsi=event.mmsi,
        first_seen=event.ts,
        last_seen=event.ts,
        ship_type=event.ship_type,
        length=event.length,
        beam=event.beam,
    )
    incoming = statement.excluded
    newer = incoming.last_seen >= Vessel.last_seen
    updates = {
        name: sa.case(
            (newer, sa.func.coalesce(incoming[name], Vessel.__table__.c[name])),
            else_=sa.func.coalesce(Vessel.__table__.c[name], incoming[name]),
        )
        for name in ("ship_type", "length", "beam")
    }
    conn.execute(
        statement.on_conflict_do_update(
            index_elements=[Vessel.mmsi],
            set_={
                "first_seen": sa.func.least(Vessel.first_seen, incoming.first_seen),
                "last_seen": sa.func.greatest(Vessel.last_seen, incoming.last_seen),
                **updates,
            },
        )
    )


def _insert_event(
    conn: sa.Connection,
    event: DasWindowEvent | AisPositionEvent,
    path: str,
    row: int,
    late: bool,
    broker_timestamp_ms: int | None,
) -> bool:
    locator = {"parquet_path": path, "parquet_row": row}
    claim = insert(IngestedEvent).values(
        event_id=event.event_id, topic=event.TOPIC, run_id=event.run_id, ts=event.ts, **locator
    )
    if conn.scalar(claim.on_conflict_do_nothing().returning(IngestedEvent.event_id)) is None:
        return False

    fields = event.model_dump(exclude={"features", "schema_version", "produced_at"})
    if isinstance(event, DasWindowEvent):
        statement = insert(DasWindow).values(**fields, late=late, broker_timestamp_ms=broker_timestamp_ms, **locator)
    else:
        statement = insert(AisPosition).values(**fields, late=late)
    if conn.scalar(statement.on_conflict_do_nothing().returning(statement.table.c.event_id)) is None:
        # A different ID already owns this sample or MMSI/timestamp in the same run.
        conn.execute(sa.delete(IngestedEvent).where(IngestedEvent.event_id == event.event_id))
        return False
    if isinstance(event, AisPositionEvent) and not late:
        _update_vessel(conn, event)
    return True


def store_batch(
    engine: sa.Engine,
    root: Path,
    topic: str,
    partition: int,
    records: list[tuple[int, bytes]],
    *,
    broker_timestamps: dict[int, int | None] | None = None,
) -> BatchResult:
    """Store a single partition's records in offset order, then return rejections for publication."""
    result = BatchResult()
    path = archive.batch_path(topic, partition)
    accepted = []
    events = [(offset, raw, validate(topic, partition, offset, raw)) for offset, raw in records]
    run_ids = {event.run_id for _, _, event in events if not isinstance(event, RejectedEvent)}
    with engine.begin() as conn:
        known = set(conn.scalars(sa.select(ScenarioRun.run_id).where(ScenarioRun.run_id.in_(run_ids))))
        for offset, raw, event in events:
            if not isinstance(event, RejectedEvent) and event.run_id not in known:
                event = rejection(topic, partition, offset, raw, f"unknown run_id {event.run_id!r}")
            if isinstance(event, RejectedEvent):
                conn.execute(
                    insert(IngestRejection)
                    .values(
                        rejection_id=event.event_id,
                        topic=topic,
                        event_id=event.source_event_id,
                        reason=event.reason,
                        payload=event.payload,
                    )
                    .on_conflict_do_nothing()
                )
                result.rejected.append(event)
                continue

            delay = event.emit_at - event.ts
            late = delay > MAX_LATENESS
            sent = broker_timestamps.get(offset) if broker_timestamps else None
            if not _insert_event(
                conn, event, path.as_posix(), len(accepted), late, sent if sent and sent > 0 else None
            ):
                result.duplicates += 1
                continue
            accepted.append((event, offset, raw))
            result.late += int(late)
            result.max_lateness_s = max(result.max_lateness_s, delay.total_seconds())
            result.progress[event.run_id] = max(result.progress.get(event.run_id, event.emit_at), event.emit_at)
        if accepted:
            archive.write_batch(root / path, accepted)
        result.accepted = len(accepted)
    return result
