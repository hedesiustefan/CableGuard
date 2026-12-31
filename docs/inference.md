# Online M1 inference

From the repository root, start the stack, apply migrations and follow the
[paired model export instructions](../training/README.md#exporting-the-paired-m1-models).
Use the same `CABLEGUARD_DATA_DIR` for ingestion and inference.

```bash
make up
make migrate
uv run python -m training.m1.export_bundle --version v1 --activate
```

Start ingestion and inference in separate terminals before starting the simulator.

```bash
uv run python -m cableguard.ingestion
make m1-online
```

## Input and recovery

[Ingestion](ingestion.md) owns validation, deduplication and simulated lateness.
M1 polls committed `das_windows` in batches of up to 64 and reads the accepted
messages through their Parquet locators. It checks each message against the
database event ID, run, timestamp and sample index. Late windows stay in the
archive. Historical rows without locators and unsupported recording days are
reported at startup or model change and skipped.

The output key is `(run_id, ts, das_sample_idx)`. After a restart, M1 picks up
eligible rows without outputs. A failed batch remains eligible, and transient
database or archive errors trigger a retry. Conflicting inserts preserve the first
result. Migration 0005 stores the broker timestamp in milliseconds on new DAS
rows. Latency measures elapsed wall time from that timestamp to output insertion.
Older rows without a broker timestamp have null latency.

## Outputs and switching

The default `m1` bundle contains one CNN and autoencoder pair per held-out UTC
recording day. The service uses the original window timestamp for fold selection.
Each graph applies its own training normalization.

| Column | Meaning |
|---|---|
| `vessel_prob` | CNN probability of a vessel within 1 km |
| `distance_m` | CNN distance estimate in metres, trained on near vessels |
| `position_m` | Attention-weighted acoustic estimate along the 2,553 m simulated cable |
| `channel_start`, `channel_end` | Shortest inclusive span containing half the attention, in original zero-based channel numbers |
| `anomaly_score` | Fraction of validation background errors at or below this window's error, from 0 to 1 |
| `model_id` | Single registered bundle version used for both networks |
| `latency_ms` | Broker timestamp to database insertion, in milliseconds |

The span accounts for removed channels 59–61. The data has no along-cable labels,
so position accuracy is unknown. A high anomaly score indicates unusual sound.
The [autoencoder evaluation](results/m1_autoencoder.md) shows that the June 25
fold flagged zero windows because its June 16 calibration cutoff was unusually
high. Synthetic anchor-drag evaluation requires [the scenario injector](https://github.com/hedesiustefan/CableGuard/issues/21).

The service checks the registry every five seconds. Activate another version with
`uv run python -m cableguard.registry activate m1 <version>`. Loading happens
in the background. The service switches the complete bundle between batches and
keeps the previous one if validation fails. The restricted app role reads the
registry. The owner role registers and activates versions.

For a baseline comparison, use `uv run python -m cableguard.inference --model m1_xgb`
with an active XGBoost version and a fresh simulator run. This model reports
presence and near-vessel distance, leaving position, channels and anomaly null.

## Replay check

Run `uv run python -m cableguard.simulator config/sim/smoke.yaml --speed 10`
with ingestion and inference running. Compare eligible DAS rows with outputs for
the new run ID. The real June 19 interval has 59 windows. Check the latency
distribution against the one-second window interval, and confirm the backlog
clears. Use the same run to inspect model IDs before and after a version switch.

The local 10× pipeline check used real June 19 windows and fixture ONNX weights.
All 59 eligible windows produced one output each, with 24 under the original
version and 35 after the switch. Median latency was 223 ms, p95 was 320 ms and
the maximum was 352 ms. The sampled backlog peaked at one window and cleared.
Repeat the check with the trained bundle to measure its latency.
