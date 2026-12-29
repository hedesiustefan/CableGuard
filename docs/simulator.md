# Simulator

Plays a scenario: reads the DAS windows and AIS traffic of a stretch of simulated time and sends them to Redpanda as events (`docs/events.md`), at real time or faster.
The code is in `cableguard/simulator/`; scenarios are YAML files in `config/sim/`.

## Running it
All commands for PowerShell, from the repo root.

```powershell
# normal run: needs Redpanda and TimescaleDB (docker compose up -d --wait redpanda timescaledb console; uv run alembic upgrade head)
uv run python -m cableguard.simulator config/sim/example.yaml

# dry run: writes the events to a file, needs neither Docker service
uv run python -m cableguard.simulator config/sim/example.yaml --dry-run out/example.jsonl

# overrides
uv run python -m cableguard.simulator config/sim/example.yaml --seed 7 --speed max --run-id try-2
```

A normal run:
1. connects to Redpanda and starts listening on `actions`;
2. registers the run, its hidden config and its public maintenance schedule in one transaction;
3. sends the events, paced by the clock;
4. sets `scenario_runs.ended_at`. A run without `ended_at` was interrupted (Ctrl+C, exit code 130) or failed.

Exit codes: 0 done, 1 run error (broker unreachable, run already exists, broken source), 2 invalid config.
`uv run` does not read `.env`; the defaults match `.env.example`. If you changed it, add `--env-file .env` after `uv run`.

## Scenario files

| Key | Meaning |
|---|---|
| `scenario` | short name (`a-z`, `0-9`, `_`); stored only in `evaluation.run_configs` |
| `seed` | every random choice in the run comes from it |
| `policy` | decision policy this run evaluates: `llm`, `rules`, `ais_only`, `oracle` |
| `run_id` | optional; see below |
| `clock.start` | first simulated instant, with timezone (dataset time, June 2023) |
| `clock.duration_s` | simulated seconds to run |
| `clock.speed` | `1` real time, `10` ten times faster, `max` no waiting |
| `broker.bootstrap_servers` | optional; default `127.0.0.1:<REDPANDA_KAFKA_PORT>` (not `localhost`, see below) |
| `das.enabled` | replay recorded acoustic windows from the processed dataset |
| `ais.enabled` | generate AIS traffic from the recorded vessel labels |
| `ais.gap_rate`, `ais.duplicate_rate`, `ais.late_rate` | per-report probabilities from 0 to 1, each defaulting to 0 |
| `maintenance.vessels` | optional list of vessels to authorize during the run |

Unknown keys are errors, so a typo stops the run instead of being ignored.

## DAS replay

Prepare the dataset with `make data`, `make etl` and `make etl-verify` (see [dataset.md](dataset.md)).
Set `das.enabled: true` in your scenario. The simulator reads `windows.parquet` and memory-maps
each day's `X.npy` as needed. It sends one `das.window` for each recorded timestamp from
`clock.start` inclusive to `clock.start + clock.duration_s` exclusive.

Both `ts` and `emit_at` use the recorded time. A complete hour has 360 events. If the reading
at 20 seconds is missing, the events at 0, 10 and 30 seconds keep those times, with no event
at 20 seconds. A malformed matrix stops the run with the sample index in the error message.

## AIS generation

Set `ais.enabled: true` in a copy of the example. It works alone or with DAS. The generator
reads the timestamp, distance and vessel metadata from `windows.parquet`. It uses the same
scenario interval as DAS, with up to 60 seconds of neighboring observations for interpolation.

The virtual cable is a 2,553 m line centered at 51.38° N, 3.18° E, bearing 315°. Local x runs
along it from the southeast endpoint and positive y points to the right. The dataset gives
only the nearest distance, so MMSI, side and along-cable movement are simulated. The generator
starts a new track on a change of ship metadata, a gap over 60 seconds or a distance change
requiring more than 35 knots. It interpolates positions between observations. At handoffs a
farther vessel can remain visible without becoming the nearest. Three background vessels stay
more than 3 km away and farther than the largest distance label in the selected interval.

Underway vessels report every 2–10 seconds. A constant distance for at least 180 seconds
is modeled as anchoring, with a report every 180 seconds. A gap drops a report. A duplicate
repeats the same payload and ID. A late report keeps its observation time and delays delivery
by 1–90 simulated seconds. Reports due at or after the run end are discarded.

### Checking the fit

After `make etl-verify`, run this from the repo root to score all 74,771 windows and regenerate
the [track plot](ais-tracks.png) for the scenario's recorded hour.

```bash
uv run python -m cableguard.simulator.ais_check config/sim/example.yaml --plot docs/ais-tracks.png
```

The acceptance check requires full coverage and a mean absolute error below 50 m for the
nearest simulated vessel at each recording timestamp. A second score uses only the latest
report delivered by that timestamp for each vessel. It expires reports after 10 seconds
underway or 180 seconds at anchor. Its error is calculated over covered windows only.
This second score includes the effects of reporting intervals, gaps and delays.

With seed 42 and all three disruption rates set to zero, the fitted tracks covered all
74,771 windows with a mean absolute error of 0.00 m to two decimal places. The delivered
reports covered the same windows with a mean absolute error of 17.01 m. The fitted score
measures how closely the tracks reproduce their input labels.

## Maintenance schedule

The simulator writes the complete schedule to `maintenance_schedule` at registration, before
the first event. A dry run validates the settings without writing to the database. Omit
`maintenance` or use an empty vessel list for a run with no scheduled work.

```yaml
maintenance:
  vessels:
    - mmsi: 205800001
      duration_s: 600
      vessel_name: Cable Surveyor
      purpose: Inspection
      x_from_m: 100
      x_to_m: 800
```

Each vessel needs a unique nine-digit MMSI and a positive whole number of seconds that fits
inside the run. The seed and MMSI determine a uniformly chosen whole-second start offset.
Different vessels may work at the same time. The optional name and purpose allow up to 100
characters each. Specify both work-area bounds in metres with `0 <= x_from_m < x_to_m <= 2553`,
or omit both for the full cable. Scheduling a vessel is independent of AIS generation.

The schedule uses simulated UTC. To find authorized vessels at an instant, filter by the
run ID and `authorized_from <= ts < authorized_to`. The SQLAlchemy predicate
`MaintenanceSchedule.active_at(run_id, ts)` applies these conditions. Rows remain available
after the run. A second registration with the same run ID fails without changing the schedule.

## Reproducibility
The same scenario file and seed always produce the same events in the same order, at any speed:
- every random number comes from `RngStreams`: one stream per source, derived from the seed and the source's name, so changing one source never shifts another;
- every `event_id` is computed from run id, source and sequence number (`cableguard.simulator.ids`), never random; a deliberately duplicated message keeps its id;
- the engine sends in order of time, then source position, then each source's own order; the clock only decides *when* to send.

`produced_at` (wall-clock send time) is the only field that differs between two runs; `sequence_fingerprint()` ignores it.
`SimConfig.fingerprint()` includes the event settings and configured maintenance vessels. It excludes speed, broker and explicit run ID and is stored in `evaluation.run_configs`.

The guarantee covers the simulator's output. Once the feedback loop is live, a closed-loop run is only identical if the decision side is too (an LLM usually is not).

## Ten-minute smoke test

Run `make smoke` from the repository root with Docker Compose and uv installed.
The command starts the local services, creates the topics and runs
[`config/sim/smoke.yaml`](../config/sim/smoke.yaml) at maximum speed. The fixture
generates 60 DAS windows and 304 AIS reports with seed 42. CI runs this check on
every pull request and push to main. The hash comparison also runs in `make test`
without Docker or a dataset download.

Run `make smoke-real` after preparing the [Marlinks-NS dataset](dataset.md) with
`make etl`. The interval from 14:00 to 14:10 UTC on June 19, 2023 contains
59 DAS windows and produces 310 AIS reports. One reading is missing, so the
test checks for a 20-second gap and compares the stored sample IDs, timestamps
and matrices with the processed dataset.

Both commands use a separate test database, a temporary Parquet archive and a
fresh consumer group. The test starts at the end of each input partition, sends
the scenario through Redpanda and waits for ingestion to commit the new offsets.
It checks both main tables and every archive entry against a dry run with the
same run ID. Run the test without other producers publishing to the same topics.
The Compose stack stays running and the broker retains the test messages.

If the test fails, check `make ps` and `docker compose exec redpanda rpk topic list`.
The consumer needs one DAS partition and three AIS partitions. An ingestion timeout
reports the remaining offsets and database counts. For a missing real dataset,
check `CABLEGUARD_DATA_DIR` and run `make etl-verify`.

## Run ids
Live services and the LLM agent see the run id, so it must not reveal the scenario.
The default is an opaque hash of the config, e.g. `run-947ce65ef330`: the same file gives the same id.
A run id can be registered only once; to run the same file again into the same database, pass `--run-id`.

## Writing a source (#11, #12, #21)
Subclass `cableguard.simulator.sources.Source`, set `name`, implement `events(ctx)` as a generator of `DasWindowEvent` / `AisPositionEvent`, and add it to `build_sources()` in `cableguard/simulator/__main__.py`.
Every event carries `ts` (when it happened) and `emit_at` (when it is sent, simulated time). Set `emit_at = ts`, or later for a late message.

Checked for you:
- by the event schema: `emit_at >= ts` (never sent before it happened), timezones on both;
- by the engine, which stops the run otherwise: `emit_at` never goes backwards within a source, lies within the run (the source may be endless; it is cut off at the end), and `run_id == ctx.run_id`.

Your responsibility (not checked): `event_id = ctx.event_id(name, seq)`, and randomness only from `ctx.rng.get(name)`. Both keep runs reproducible.

React to the feedback loop by overriding `on_action(action, ctx)`. Actions are applied between two events; each source has already prepared one event in advance, so a change shows from the one after it.

## Time for consumers (ingestion, fusion, evaluation)
Use simulated time only: lateness is `emit_at - ts`, and the run has reached the largest `emit_at` seen so far on either topic. Never use `produced_at` or the wall clock for logic: they change with `--speed` and load, and results would change with them.
The run has ended when `scenario_runs.ended_at` is set; close the last buckets then. Details in "Simulated time" in docs/events.md.

## After pulling this change: restart Redpanda, and empty old topics
Two separate things, both PowerShell from the repo root:

1. **Restart Redpanda with the new address** (only if your Redpanda was started before the `127.0.0.1` change below). Messages are kept:
   ```powershell
   docker compose up -d --wait --force-recreate redpanda console
   ```
2. **Empty the topics of old-schema messages** (after a schema change, e.g. version 1 test messages from before `emit_at`; consumers reject them). Redpanda keeps its data in the `redpanda-data` volume, so a restart does not do this. Delete the two simulator topics and create them again:
   ```powershell
   docker compose exec redpanda rpk topic delete das.window ais.position
   docker compose run --rm topics
   ```
   The second command recreates any missing topic with the right partitions and leaves the others alone.

## Connecting to Redpanda: use 127.0.0.1, not localhost
On Windows, `localhost` resolves to IPv6 `::1` first. Docker publishes Redpanda only on `127.0.0.1`, and kafka-python hangs on `::1` until it times out instead of trying IPv4.
So every Kafka client in this project (simulator, ingestion, tests) connects to `127.0.0.1:19092`, and `docker-compose.yml` advertises `127.0.0.1` too: after the first contact, clients reconnect to the advertised address.

## Load
Building and validating one DAS event takes about 0.3 ms, so the simulator can produce thousands per second; real time needs 0.1 per second.
When it falls behind (high-load scenario), it never skips events: it sends the next one at once and logs the lag (`max lag` in the summary).
