SHELL := /usr/bin/env bash
PYTHON ?= python3.11
CONFIG ?= configs/qwen3_06b_lora.yaml
PROMPT ?= ¿Cuál es el plazo de devolución?

.PHONY: setup dataset train eval infer test lint clean

setup:
	$(PYTHON) -m venv .venv
	source .venv/bin/activate && pip install -U pip
	source .venv/bin/activate && pip install --index-url https://download.pytorch.org/whl/cu124 torch || true
	source .venv/bin/activate && pip install -e ".[dev]"

dataset:
	source .venv/bin/activate && python scripts/make_dataset.py --output data/processed/ecommerce_es.jsonl --n 120

train:
	source .venv/bin/activate && python -m lora_domain_adapter.train --config $(CONFIG)

eval:
	source .venv/bin/activate && python -m lora_domain_adapter.evaluate --config $(CONFIG) --max-samples 12

infer:
	source .venv/bin/activate && python -m lora_domain_adapter.infer --config $(CONFIG) --prompt "$(PROMPT)"

test:
	source .venv/bin/activate && pytest

lint:
	source .venv/bin/activate && ruff check src scripts tests

clean:
	rm -rf .venv .pytest_cache .ruff_cache outputs data/processed
