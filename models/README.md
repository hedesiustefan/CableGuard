# models/

Exported model artifacts, one folder per `<name>/<version>/`. Not committed to git.

Each folder holds the model files and a `card.json` (data hash, metrics, training date, settings,
library versions, git commit). The `model_registry` table points to the folder; inference loads the
version marked active.

## Paired M1 bundle

Follow the [export steps](../training/README.md#exporting-the-paired-m1-models).
To export and register a new version, omit `--no-register`. Activate a registered
version with `uv run python -m cableguard.registry activate m1 v1`, or add
`--activate` to the export command to register and activate in one step.
Use a new version name for each export.

The bundle contains two ONNX networks and a calibration array per UTC test day.
Both networks accept batches of 247 × 100 ETL windows. Each graph includes its
own normalization. The CNN produces vessel probability, distance, acoustic
position and attention. The autoencoder produces the mean error of the 13
highest-error channels. Its calibration array maps that error to a percentile.
The loader checks the complete bundle and tests predictions before a switch.

## XGBoost baseline

    make m1-export                                  # train, export and register a new m1_xgb version
    uv run python -m training.m1.export --activate  # same, and make it active
    make models                                     # list versions, * = active
    uv run python -m cableguard.registry activate m1_xgb <version>

Switching the active version needs no code change. XGBoost models are
saved in XGBoost's own JSON format, which loads across XGBoost versions and runs no code on load
(unlike joblib/pickle). Set `CABLEGUARD_MODELS_DIR` to keep the folder elsewhere.

`card.json` stores a SHA-256 per model file. Loading and activating check them, so a changed or
missing file is refused, and `activate` fails before switching if the folder does not load. Only
the owner database role can register or activate (migration 0004); live services only read.
