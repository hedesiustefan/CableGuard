-include .env
export

.PHONY: help install lint format test smoke smoke-real up down nuke ps psql data etl etl-verify m1-export models m1-online

help:
	@echo "install  install Python deps (uv) and the pre-commit hooks"
	@echo "lint     ruff lint + format check"
	@echo "format   apply ruff fixes and formatting"
	@echo "test     run the tests"
	@echo "smoke    run the ten-minute pipeline test with generated data"
	@echo "smoke-real  run the same test with the local Marlinks-NS dataset"
	@echo "up       start Redpanda, Console and TimescaleDB, create topics"
	@echo "down     stop the stack (keeps data)"
	@echo "nuke     stop the stack and delete its volumes"
	@echo "ps       show stack status"
	@echo "psql     open psql in the database"
	@echo "migrate  apply all database migrations (alembic upgrade head)"
	@echo "data     download the Marlinks-NS dataset and check its MD5"
	@echo "etl      HDF5 -> per-day log-energy shards, folds and normalisation stats"
	@echo "etl-verify  check the ETL output against the hashes in its manifest"
	@echo "m1-export   train M1 XGBoost on all days, export to models/ and register it"
	@echo "models      list registered model versions (* = active)"
	@echo "m1-online   score das.window with the active M1 model into m1_outputs"

install:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -q

smoke: up
	uv run pytest -q -s tests/smoke.py::test_fixture

smoke-real: up
	uv run pytest -q -s tests/smoke.py::test_real

up:
	docker compose up -d --wait redpanda timescaledb console
	docker compose run --rm topics

down:
	docker compose down

nuke:
	docker compose down -v

ps:
	docker compose ps

psql:
	docker compose exec timescaledb psql -U $${POSTGRES_USER:-cableguard} -d $${POSTGRES_DB:-cableguard}
migrate:
	uv run alembic upgrade head

data:
	uv run python -m cableguard.etl.download --dest $${CABLEGUARD_DATA_DIR:-data}/raw

etl:
	uv run python -m cableguard.etl.etl

etl-verify:
	uv run python -m cableguard.etl.etl --verify

m1-export:
	uv run python -m training.m1.export

models:
	uv run python -m cableguard.registry list

m1-online:
	uv run python -m cableguard.inference
