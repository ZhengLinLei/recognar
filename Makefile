PY ?= .venv/bin/python

.PHONY: venv install lint format typecheck test check clean

venv:
	python3 -m venv .venv

install: venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev,video]"

lint:
	$(PY) -m ruff check src tests eval examples
	$(PY) -m ruff format --check src tests eval examples

format:
	$(PY) -m ruff check --fix src tests eval examples
	$(PY) -m ruff format src tests eval examples

typecheck:
	$(PY) -m mypy
	$(PY) -m mypy -p eval -p examples

test:
	$(PY) -m pytest -m "not integration and not gpu"

check: lint typecheck test

clean:
	rm -rf .venv .mypy_cache .pytest_cache .ruff_cache build dist *.egg-info
