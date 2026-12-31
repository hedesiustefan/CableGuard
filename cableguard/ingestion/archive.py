"""Immutable Parquet batches. The database is the index of committed rows."""

import os
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from cableguard.common.events import AisPositionEvent, DasWindowEvent


def batch_path(topic: str, partition: int) -> Path:
    # A retry may contain a different set of offsets. Never overwrite a committed batch.
    return Path("ingestion") / topic / str(partition) / f"{uuid4().hex}.parquet"


def write_batch(path: Path, rows: list[tuple[DasWindowEvent | AisPositionEvent, int, bytes]]) -> None:
    """Write original bytes in the same order as the zero-based database row locators."""
    table = pa.table(
        {
            "event_id": [str(event.event_id) for event, _, _ in rows],
            "run_id": [event.run_id for event, _, _ in rows],
            "ts": [event.ts for event, _, _ in rows],
            "emit_at": [event.emit_at for event, _, _ in rows],
            "produced_at": [event.produced_at for event, _, _ in rows],
            "offset": [offset for _, offset, _ in rows],
            "raw": [raw for _, _, raw in rows],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("xb") as stream:
            pq.write_table(table, stream, compression="zstd", use_dictionary=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_message(path: Path, row: int) -> bytes:
    """Read the exact wire message at a committed archive locator."""
    return read_messages(path, [row])[0]


def read_messages(path: Path, rows: list[int]) -> list[bytes]:
    """Read the raw column once for all selected rows from the same immutable batch."""
    raw = pq.read_table(path, columns=["raw"])["raw"]
    if any(not 0 <= row < len(raw) for row in rows):
        raise IndexError(f"archive row outside {path}")
    return [raw[row].as_py() for row in rows]
