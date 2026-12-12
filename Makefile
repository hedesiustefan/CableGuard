.PHONY: help install lint format test

help:
	@echo "install  install Python deps (uv) and the pre-commit hooks"
	@echo "lint     ruff lint + format check"
	@echo "format   apply ruff fixes and formatting"
	@echo "test     run the tests"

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
