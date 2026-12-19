# Database

TimescaleDB (PostgreSQL 16) from `docker compose`, host port 5433.
Tables are defined once as SQLAlchemy models in `cableguard/common/db.py`; Alembic migrations in `migrations/` create and change them.
The large DAS feature matrices are not stored here, only their metadata (they stay in Parquet, see `docs/architecture.md`).

## Layout
- **Hypertables** (split into 1-day chunks by `ts`): `das_windows`, `ais_positions`, `m1_outputs`, `m2_scores`. Every primary and unique key on them must include `ts`.
- **Ordinary tables:** `vessels`, `contacts`, `decisions`, `agent_tool_calls`, `actions`, `maintenance_schedule`, `model_registry`, `ingest_rejections`.
- **`evaluation.sim_ground_truth`:** what the simulator really did; read only by evaluation.

## Users
- `cableguard` (`POSTGRES_USER`): owner, runs migrations.
- `cableguard_app` (`APP_DB_USER`): for the live services. Reads and writes every table in `public`, including tables added by later migrations; cannot change `alembic_version` and cannot see the `evaluation` schema. Created by the first migration.

Code connects with `get_engine("app")`, or `get_engine("owner")` for admin work.

## ER diagram

Solid lines are foreign keys; dotted lines are links by value (`mmsi`, `ts` + `das_sample_idx`) without a foreign key.

```mermaid
erDiagram
    contacts ||--o{ m2_scores : "scored as"
    contacts ||--o{ decisions : "decided on"
    contacts ||--o{ actions : "acted on"
    decisions ||--o{ agent_tool_calls : "made"
    decisions ||--o{ actions : "resulted in"
    model_registry ||--o{ m1_outputs : "produced"
    model_registry ||--o{ m2_scores : "produced"
    model_registry ||--o{ decisions : "used by"
    das_windows ||..o| m1_outputs : "ts + das_sample_idx"
    vessels ||..o{ ais_positions : mmsi
    vessels ||..o{ contacts : "matched_mmsi"
    vessels ||..o{ maintenance_schedule : mmsi

    das_windows {
        timestamptz ts PK
        int das_sample_idx PK
        uuid event_id
        bool late
        text parquet_path
    }
    ais_positions {
        timestamptz ts PK
        bigint mmsi PK
        uuid event_id
        float lat
        float lon
        float sog
        smallint nav_status
    }
    m1_outputs {
        timestamptz ts PK
        int das_sample_idx PK
        float vessel_prob
        float distance_m
        float anomaly_score
        int model_id FK
    }
    m2_scores {
        timestamptz ts PK
        bigint contact_id PK, FK
        float dark_contact
        float anchored_loitering
        float spoofing
        float bottom_contact
    }
    vessels {
        bigint mmsi PK
        string ship_type
        float length
        float beam
    }
    contacts {
        bigint contact_id PK
        bigint matched_mmsi "NULL = dark"
        string status
    }
    decisions {
        bigint decision_id PK
        bigint contact_id FK
        string route
        string action
        string rejected_action
        jsonb llm_messages
    }
    agent_tool_calls {
        bigint id PK
        bigint decision_id FK
        string tool
        jsonb args
    }
    actions {
        bigint action_id PK
        bigint decision_id FK
        string action
        text outcome
    }
    model_registry {
        int model_id PK
        string name
        string version
        bool active
    }
    maintenance_schedule {
        int id PK
        bigint mmsi
        timestamptz authorized_from
        timestamptz authorized_to
    }
    ingest_rejections {
        bigint id PK
        string topic
        text reason
    }
    sim_ground_truth {
        bigint id PK
        string run_id
        string kind
        float cost
    }
```

## Scenarios

All commands are for PowerShell, from the repo root. `uv run` does not read `.env`: the defaults match `.env.example`, so this only matters if you changed a value there; then add `--env-file .env` after `uv run`.

### First setup (fresh clone)
```powershell
Copy-Item .env.example .env
uv sync
docker compose up -d --wait timescaledb
uv run alembic upgrade head
uv run alembic current              # 0001 (head), or the latest number
```

### After pulling `main` (someone added a migration)
```powershell
git pull
uv sync
uv run alembic upgrade head         # applies only the migrations your database is missing
```

### Adding a table or a column
1. On your issue branch, with the database up and at the latest migration:
   ```powershell
   uv run alembic upgrade head
   ```
2. Change the models in `cableguard/common/db.py`.
3. Generate the migration, with the next free number:
   ```powershell
   uv run alembic history              # shows the last number, e.g. 0001
   uv run alembic revision --autogenerate --rev-id 0002 -m "add vessel name"
   ```
4. Read the new file in `migrations/versions/`. Add by hand what Alembic cannot see:
   - a new hypertable: `op.execute("SELECT create_hypertable('<table>', by_range('ts', INTERVAL '1 day'), create_default_indexes => false)")` after `op.create_table`, and `ts` in every primary and unique key;
   - a new table in the `evaluation` schema: nothing extra (the app user still cannot see it);
   - a new table in `public`: nothing extra (the app user gets access automatically).
5. Apply and check it, both ways:
   ```powershell
   uv run alembic upgrade head
   uv run alembic check                # No new upgrade operations detected.
   uv run alembic downgrade -1
   uv run alembic upgrade head
   uv run pytest tests/test_db_schema.py -v
   ```
6. Commit the model change and the migration together, in one PR.

### Undo the last migration (local)
```powershell
uv run alembic downgrade -1
```
To change a migration that is still only on your branch: downgrade, edit the file, upgrade again.
A migration that is already on `main` is never edited: write a new one that fixes it.

### Reset the database
Keeps Redpanda and everything else, empties only the schema:
```powershell
uv run alembic downgrade base
uv run alembic upgrade head
```
Deletes all Docker data, including Redpanda topics (recreate them afterwards):
```powershell
docker compose down -v
docker compose up -d --wait redpanda timescaledb console
docker compose run --rm topics
uv run alembic upgrade head
```

### Two branches added the same migration number
After rebasing on `main`, `uv run alembic heads` shows two heads. Rename your file and its `revision` to the next free number (e.g. `0003`), set `down_revision` to the number now on `main`, then downgrade and upgrade again.

### Looking inside
```powershell
uv run alembic current              # which migration the database is at
uv run alembic history              # all migrations
uv run alembic upgrade head --sql   # print the SQL instead of running it
docker compose exec timescaledb psql -U cableguard -d cableguard -c "\dt"
docker compose exec timescaledb psql -U cableguard -d cableguard -c "SELECT hypertable_name FROM timescaledb_information.hypertables;"
```

## Tests
`tests/test_db_schema.py` builds a separate `cableguard_test` database, runs all migrations, checks the tables, hypertables, the app user's rights and a downgrade, then deletes it. It is skipped when no TimescaleDB is running (as in CI).
```powershell
docker compose up -d --wait timescaledb
uv run pytest tests/test_db_schema.py -v
```
