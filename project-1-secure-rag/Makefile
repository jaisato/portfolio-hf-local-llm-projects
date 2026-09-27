SHELL := /usr/bin/env bash
PYTHON ?= python3.11
QUESTION ?= ¿Qué documentos están indexados?

.PHONY: setup pull-models up down logs ingest reset-index ask test lint security-egress clean

setup:
	$(PYTHON) -m venv .venv
	source .venv/bin/activate && pip install -U pip
	source .venv/bin/activate && pip install --index-url https://download.pytorch.org/whl/cu124 torch || true
	source .venv/bin/activate && pip install -e ".[dev]"

pull-models:
	source .venv/bin/activate && python scripts/pull_models.py

up:
	docker compose up --build

down:
	docker compose down --remove-orphans

logs:
	docker compose logs -f api

ingest:
	source .venv/bin/activate && python scripts/ingest.py --docs-path data/docs

reset-index:
	source .venv/bin/activate && python scripts/ingest.py --docs-path data/docs --reset

ask:
	source .venv/bin/activate && python scripts/query.py --question "$(QUESTION)"

test:
	source .venv/bin/activate && pytest

lint:
	source .venv/bin/activate && ruff check app scripts tests

security-egress:
	docker compose exec api python scripts/check_egress.py

clean:
	rm -rf .venv .pytest_cache .ruff_cache qdrant_storage grafana_storage prometheus_data
