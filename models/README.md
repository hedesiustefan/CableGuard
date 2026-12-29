# models/

Exported model artifacts, one folder per `<name>/<version>/`. Not committed to git.

Each folder holds the model files and a `card.json` (data hash, metrics, training date, settings,
library versions, git commit). The `model_registry` table points to the folder; inference loads the
version marked active.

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
