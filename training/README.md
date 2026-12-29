# training/

Offline training scripts and notebooks (Colab). Exported models go to `models/`.

## M1 XGBoost

From the repository root, prepare the [Marlinks-NS dataset](../docs/dataset.md), then run
`uv run python -m training.m1.baseline` and `uv run python -m training.m1.report`.
The first command trains both protocols and resumes matching checkpoints under
`$CABLEGUARD_DATA_DIR/m1`. The second writes [the results](../docs/results/m1_baseline.md)
only after all ten days are complete for both tasks and protocols.

Use `--protocol cableguard --fold 0` on the training command for a single-day timing check.
Use `--protocol published` to run only the public reproduction.

## Exporting M1

`uv run python -m training.m1.export` reuses (or computes) the CableGuard-protocol CV results for
the model card, trains the same settings on all ten days, writes `models/m1_xgb/<version>/` and
registers it. Add `--activate` to make it the version inference uses, or `--no-register` to skip
the database. See [models/README.md](../models/README.md).
