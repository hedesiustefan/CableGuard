# Ingestion

Start the local stack and apply the database migrations from the repository root.

```bash
make up
make migrate
uv run python -m cableguard.ingestion
```

The service uses the restricted app account and Redpanda at `127.0.0.1:19092` by default.
Use `uv run --env-file .env python -m cableguard.ingestion` for custom settings.
The simulator registers runs before publishing. Start a normal simulator run in another
terminal with one or both sources enabled. A simulator dry run writes only a local file.
Stop ingestion with Ctrl+C or SIGTERM. It finishes the current batch before closing.

## What gets stored

The `cableguard-ingestion` consumer group reads `das.window` and `ais.position` from its
committed offsets. A new group starts at the earliest available messages. Messages from
old test runs absent from the database are rejected as unknown runs.

The service validates the [event schemas](events.md) and checks that the run exists.
Invalid messages go to `ingest_rejections` and `ingest.rejected` with a reason and the
source ID when readable. JSON objects are retained when representable in JSONB.
For unreadable input the broker rejection includes decoded text, with replacement
characters for invalid UTF-8. The database stores the reason and any readable source ID.

The first accepted event ID wins across both topics. The same DAS sample at the same time
or AIS report for the same MMSI and time is also a duplicate within a run. Duplicates
are counted and skipped. A valid observation can appear in another run with a new ID.
On-time AIS reports update the vessel's first and last observation times and metadata.

Both streams use simulated time. An event is late when `emit_at - ts > 60 seconds`.
Exactly 60 seconds is eligible for live use. Late rows stay available for replay.
Live readers should filter by `run_id` and `late = false`. Use `--debug` to see the
greatest simulated send time observed per run across both topics during this process.
Each committed batch logs input events per second, remaining broker offsets, maximum
simulated lateness in seconds, and accepted, duplicate, late and rejected counts.
The accepted count includes late rows.

## Archive lookup

Accepted messages are stored as immutable Parquet batches under
`$CABLEGUARD_DATA_DIR/ingestion/<topic>/<partition>/` (default root `data`).
Each row contains the original bytes, broker offset, event ID, run ID and timestamps.
Query `ingested_events` for the relative `parquet_path` and zero-based `parquet_row`.
The DAS table also carries both fields. To recover a matrix from a newly ingested row:

```python
from cableguard.common.events import DasWindowEvent
from cableguard.etl.dataset import data_dir
from cableguard.ingestion.archive import read_message

raw = read_message(data_dir() / parquet_path, parquet_row)
matrix = DasWindowEvent.from_bytes(raw).features_array()
```

Migration `0003` backfills historical IDs and preserves existing DAS paths. Historical
rows have no batch row number. If IDs already conflict, the migration stops and rolls
back so the conflicts can be resolved before retrying.

## Recovery

Each partition batch writes a temporary file and renames it before committing its database
transaction. The consumer commits the next offset only after the transaction succeeds and
Redpanda acknowledges any rejections. Restart after a failure to retry uncommitted records.
Already committed events are skipped. A rejection can be published again with the same
ID if the service stopped before committing the offset. Its database row stays unique.

An interrupted write can leave a `.tmp` file or an unreferenced Parquet batch. Readers
should follow database locators. With ingestion stopped, compare paths relative to the data
root against `SELECT DISTINCT parquet_path FROM ingested_events WHERE parquet_path IS NOT NULL`
to identify unreferenced files.
