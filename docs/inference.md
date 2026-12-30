# Online M1 inference

```bash
make up && make migrate
uv run python -m training.m1.export --activate   # once: an active m1_xgb in the registry
make m1-online                                   # uv run python -m cableguard.inference
```

The `cableguard-m1` consumer group reads `das.window`, applies the same checks as
[ingestion](ingestion.md) (schema, known run, not late), averages each window over its 247
channels and runs the active `m1_xgb`. Each window becomes one row in `m1_outputs`:

| Column | Meaning |
|---|---|
| `vessel_prob` | probability of a vessel within 1 km |
| `distance_m` | estimated distance, only when `vessel_prob >= 0.5` (the regressor knows only near vessels) |
| `model_id` | registry version that scored the window |
| `latency_ms` | wall clock from the broker send time to the stored output |

Rows are keyed by `(run_id, ts, das_sample_idx)` and inserted with `ON CONFLICT DO NOTHING`, so a
replay after a crash does not duplicate or overwrite outputs. The offset is committed only after
the rows are stored. Late, invalid and unknown-run windows are counted in the log and skipped;
ingestion records the rejections.

## Switching models

The service checks the registry every 5 s. When another version is activated
(`python -m cableguard.registry activate m1_xgb <version>`) it loads it in a background thread
and keeps scoring with the current one until the new one is ready, so a switch does not stall
the stream. A version that fails to load is logged and the current model stays in use. The
service runs as the app user and can only read the registry.

## Checked at 10x replay

Two ten-minute stretches of 2023-06-19 replayed with `--speed 10` (one window per second):
59 windows each, median latency 150 ms, maximum 309 ms, including a model switch mid-run.
