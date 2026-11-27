PY ?= .venv/bin/python

.PHONY: venv install lint format typecheck test check clean

venv:
	python3 -m venv .venv

install: venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev,video]"

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

format:
	$(PY) -m ruff check --fix src tests
	$(PY) -m ruff format src tests

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest -m "not integration and not gpu"

check: lint typecheck test

clean:
	rm -rf .venv .mypy_cache .pytest_cache .ruff_cache build dist *.egg-info
