SHELL := /usr/bin/env bash
PYTHON ?= python3.11
TASK ?= Analiza el sentimiento de: Me encanta el envío rápido

.PHONY: setup pull-models up-observability down-observability build-runtime run api test lint clean

setup:
	$(PYTHON) -m venv .venv
	source .venv/bin/activate && pip install -U pip
	source .venv/bin/activate && pip install --index-url https://download.pytorch.org/whl/cu124 torch || true
	source .venv/bin/activate && pip install -e ".[dev]"

pull-models:
	source .venv/bin/activate && python scripts/pull_models.py

up-observability:
	docker compose -f docker-compose.observability.yml up -d

down-observability:
	docker compose -f docker-compose.observability.yml down --remove-orphans

build-runtime:
	docker build -f runtime/Dockerfile.hf -t agent-hf-runtime:local .

run:
	source .venv/bin/activate && python -m app.cli --task "$(TASK)"

api:
	source .venv/bin/activate && uvicorn app.main:app --host $${API_HOST:-127.0.0.1} --port $${API_PORT:-8010}

test:
	source .venv/bin/activate && pytest

lint:
	source .venv/bin/activate && ruff check app scripts tests tools

clean:
	rm -rf .venv .pytest_cache .ruff_cache work/tmp
