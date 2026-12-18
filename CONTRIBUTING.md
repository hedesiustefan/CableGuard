# Contributing

## Branches
- Branch from `main`, one branch per issue: `issue-<n>-<short-topic>` (e.g. `issue-9-etl`).
- Never commit directly to `main`.

## Pull requests
- One issue per PR. Put `Closes #<n>` in the description so the issue closes on merge.
  For work that only covers part of an issue, write `Part of #<n>` instead.
- CI (ruff + pytest) must be green before merging.
- Keep data out of git: no `.h5`, `.npy`, `.parquet` or model weights (see `.gitignore`).

## Local setup
```bash
make install   # uv sync + pre-commit hooks
make lint      # ruff check + format check
make test      # pytest
```
Run `make format` to apply ruff fixes and formatting.

## Commits
Short imperative messages with a type prefix: `feat:`, `fix:`, `chore:`, `docs:`, `test:`.
