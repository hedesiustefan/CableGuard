-include .env
export

.PHONY: help install lint format test up down nuke ps psql

help:
	@echo "install  install Python deps (uv) and the pre-commit hooks"
	@echo "lint     ruff lint + format check"
	@echo "format   apply ruff fixes and formatting"
	@echo "test     run the tests"
	@echo "up       start Redpanda, Console and TimescaleDB, create topics"
	@echo "down     stop the stack (keeps data)"
	@echo "nuke     stop the stack and delete its volumes"
	@echo "ps       show stack status"
	@echo "psql     open psql in the database"
	@echo "migrate  apply all database migrations (alembic upgrade head)"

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
