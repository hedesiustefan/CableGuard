# Events

Contract between producers and consumers on the four Redpanda topics.
The schemas are Pydantic models in `cableguard/common/events.py`; shared names and limits in `cableguard/common/constants.py`.
Field names match the database columns (`docs/database.md`), so ingestion can copy them across.

## Topics

| Topic | Event | Producer | Consumers | Partitions | Key |
|---|---|---|---|---|---|
| `das.window` | `DasWindowEvent` | simulator (DAS replayer) | ingestion | 1 | none (order kept) |
| `ais.position` | `AisPositionEvent` | simulator (AIS generator) | ingestion | 3 | `mmsi` (one vessel stays in order) |
| `actions` | `ActionEvent` | action guard / rules | simulator (feedback loop) | 1 | `contact_id` |
| `ingest.rejected` | `RejectedEvent` | ingestion | debugging, evaluation | 1 | none |

## Wire format
- One JSON object per message, UTF-8, so every message can be read in the Redpanda Console.
- Unknown fields are rejected, and so are NaN and infinity in any number.
- Producers send `event.to_bytes()` with `event.key()`; consumers call `parse_event(topic, message)`, which raises `pydantic.ValidationError` for anything invalid.

## Common fields

| Field | Type | Rule |
|---|---|---|
| `event_id` | UUID | unique per event. Generated if not given; a producer that retries, or that must match a database row (`actions.event_id`), passes it in. The database deduplicates by its primary keys, not by `event_id` |
| `schema_version` | int | only `1` is accepted |
| `ts` | timestamp | when it happened (simulation time); must have a timezone, stored in UTC |
| `produced_at` | timestamp | when it was sent (wall clock), UTC |

## `das.window`

| Field | Type | Rule |
|---|---|---|
| `run_id` | string | 1-64 characters; the run in `scenario_runs`. Must not reveal the scenario (e.g. not `dark_drag-42`): live services see it |
| `das_sample_idx` | int | ≥ 0; row in the source HDF5 file |
| `features` | string | base64 of float32 little-endian, row-major `(channel, band)`; exactly 247 × 100 values (channels 59-61 removed), all finite |

The values are log-energies from the ETL, so they are usually negative.
A message is about 132 KB, well under Redpanda's 1 MB limit.
Build and read the matrix with numpy instead of handling base64 by hand:
```python
event = DasWindowEvent.from_array(ts=ts, das_sample_idx=idx, features=window)  # window: (247, 100)
window = event.features_array()  # back to (247, 100) float32
```

## `ais.position`

| Field | Type | Rule |
|---|---|---|
| `run_id` | string | 1-64 characters; the run in `scenario_runs`. Must not reveal the scenario (e.g. not `dark_drag-42`): live services see it |
| `mmsi` | int | 9 digits |
| `lat`, `lon` | float | -90..90, -180..180 |
| `sog` | float or null | knots, 0..102.2 |
| `cog` | float or null | degrees, 0..<360 |
| `heading` | float or null | degrees, 0..<360 |
| `nav_status` | int or null | AIS navigational status, 0..15 |
| `ship_type` | string or null | at most 50 characters (dataset vessel types, e.g. `Container Ship`) |
| `length`, `beam` | float or null | metres, > 0 |

AIS "not available" codes are turned into null: `sog` 102.3, `cog` 360, `heading` 511.

## `actions`

| Field | Type | Rule |
|---|---|---|
| `run_id` | string | 1-64 characters; the run in `scenario_runs`. Must not reveal the scenario (e.g. not `dark_drag-42`): live services see it |
| `decision_id`, `contact_id` | int | ≥ 1; rows in `decisions` and `contacts` |
| `action` | string | one of `log`, `monitor`, `vhf_hail`, `coast_guard_alert`, `reroute_traffic` |
| `justification` | string | not empty |
| `mmsi` | int or null | the vessel to act on; null for a dark contact |
| `position_m` | float or null | along-cable position of the contact, so the simulator can find a dark vessel |

## `ingest.rejected`

| Field | Type | Rule |
|---|---|---|
| `topic` | string | where the message came from |
| `reason` | string | not empty; the validation error |
| `source_event_id` | UUID or null | the original `event_id`, if it could be read (stored as `event_id` in `ingest_rejections`) |
| `payload` | object or null | the original message, if it was valid JSON |
| `raw` | string or null | otherwise the original bytes as text (not stored in `ingest_rejections`, only on the topic) |

Here `ts` is when the message was rejected. It has no `run_id`: an unreadable message has none.

## Changing a schema
- Adding an optional field or loosening a rule: change the model and the tables above, keep `schema_version`. Consumers reject unknown fields, so deploy the consumers before the producers.
- Renaming or removing a field, or changing its meaning: raise `schema_version` to 2. Consumers must accept both versions until no version 1 messages are left on the topic, then drop version 1.
- Keep the matching database column in step (`cableguard/common/db.py`, new migration).
- Add a valid and an invalid example to `tests/test_events.py`.
