# AGENTS.md

Instructions for AI coding agents working in this repo. Humans: see `CONTRIBUTING.md`.

## Project
CableGuard correlates DAS (fiber-optic acoustic sensing) and AIS (vessel reports) to protect a submarine cable.
`docs/architecture.md` is the source of truth for design decisions; work is tracked in GitHub issues.

## Layout
- `cableguard/`: all Python code, one subpackage per component (`agent`, `api`, `common`, `etl`, `fusion`, `inference`, `ingestion`, `mcp_server`, `simulator`)
- `tests/`: pytest tests
- `config/`: YAML settings (scenarios, thresholds)
- `training/`: offline notebooks and training scripts
- `ui/`: frontend
- `docs/`: architecture and dataset notes
- `data/`, `models/*/`: local only, never committed

## Commands
```bash
uv sync                      # install deps from uv.lock
make lint                    # ruff check + format check
make format                  # apply ruff fixes and formatting
make test                    # pytest
make up / make down          # Redpanda, Console, TimescaleDB
```
On Windows without `make`, run the commands from the `Makefile` directly.

## Rules
- Never commit to `main`; work on `issue-<n>-<short-topic>` and open a PR with `Closes #<n>` (or `Part of #<n>`).
- Add dependencies with `uv add <pkg>` (`uv add --dev <pkg>` for tools); never `pip install`, never edit `uv.lock` by hand, commit it with `pyproject.toml`.
- Never commit data, model weights or `.env` (see `.gitignore`); add new variables to `.env.example`.
- Python 3.11, ruff with line length 120; `make lint test` must pass before a commit.
- Commit messages: short and imperative, prefixed `feat:`, `fix:`, `chore:`, `docs:` or `test:`.
- Read `X` from the HDF5 file in chunk-aligned blocks (see `docs/dataset.md`); never load it whole.
