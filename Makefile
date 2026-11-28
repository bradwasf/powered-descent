RUNS    ?= 1000
WORKERS ?= 5

.PHONY: all setup test test-all lint solve mc mc-vacuum envelope stress plots report \
        viewer-data viewer media clean

all: solve mc mc-vacuum envelope stress plots viewer media report

setup:
	uv sync
	cd viewer && npm ci

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

solve:
	uv run pdg solve

mc:
	uv run pdg mc --runs $(RUNS) --workers $(WORKERS) --model aero

mc-vacuum:
	uv run pdg mc --runs $(RUNS) --workers $(WORKERS) --model vacuum

stress:
	uv run pdg stress --workers $(WORKERS)

envelope:
	uv run pdg envelope --workers $(WORKERS) --density 2

plots:
	uv run pdg plots

report:
	uv run pdg report

viewer-data:
	uv run pdg viewer-data

viewer: viewer-data
	cd viewer && npm ci && npm run build

media: viewer
	uv run --group media playwright install chromium
	uv run --group media python scripts/capture.py shots
	uv run --group media python scripts/capture.py hero --flight 2

clean:
	rm -rf results/logs .pytest_cache .ruff_cache viewer/node_modules
