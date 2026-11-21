# Cross-platform note: Windows users without make can use the equivalent PowerShell tasks:
#   ./tasks.ps1 <target>     e.g.  ./tasks.ps1 setup ; ./tasks.ps1 train
PY ?= python
export PYTHONPATH := src

.PHONY: help setup data data-uci train evaluate test test-fast lint format typecheck security run run-live \
        api dashboard research benchmark screenshots docker-up docker-down clean all

help:            ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n",$$1,$$2}'

setup:           ## install package + all extras (editable)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[all]"

data:            ## generate labelled synthetic history + build lakehouse layers
	$(PY) scripts/download_data.py --dataset synthetic

data-uci:        ## download UCI household power (CC BY 4.0) + build lakehouse
	$(PY) scripts/download_data.py --dataset uci

train:           ## walk-forward benchmark, train + calibrate champion, register (MLflow)
	$(PY) scripts/train.py

evaluate:        ## evaluate champion on the temporal hold-out
	$(PY) scripts/evaluate.py

test:            ## full test suite with coverage
	$(PY) -m pytest --cov -m "not kafka"

test-fast:       ## unit tests only
	$(PY) -m pytest tests/unit -q

lint:            ## ruff + black --check
	ruff check src tests scripts research
	black --check src tests scripts research

format:          ## auto-format
	ruff check --fix src tests scripts research
	black src tests scripts research

typecheck:       ## mypy
	mypy

security:        ## bandit + pip-audit
	bandit -c pyproject.toml -r src scripts -ll
	pip-audit || true

run:             ## local pipeline: simulator -> processor -> SQLite (3000 events, fast)
	$(PY) scripts/run_pipeline.py --mode local --events 3000 --reset

run-live:        ## local pipeline in real time, forever (Ctrl+C to stop)
	$(PY) scripts/run_pipeline.py --mode local --realtime --events 0

api:             ## REST API on http://127.0.0.1:8000/docs
	$(PY) -m decision_engine.cli serve

dashboard:       ## Streamlit dashboard on http://localhost:8501
	$(PY) -m decision_engine.cli dashboard

research:        ## run every research experiment + regenerate the report
	$(PY) research/experiments/run_all.py

benchmark:       ## latency / throughput / memory benchmark
	$(PY) scripts/benchmark.py --events 3000

screenshots:     ## capture dashboard screenshots into docs/images (needs playwright + chrome)
	$(PY) scripts/capture_screenshots.py

docker-up:       ## full stack (Redpanda, Postgres, Redis, MLflow, worker, producer, API, dashboard)
	docker compose up --build -d

docker-down:
	docker compose down

all: data train run research benchmark   ## reproduce everything end to end

clean:
	$(PY) -c "import shutil,glob;[shutil.rmtree(p,ignore_errors=True) for p in glob.glob('**/__pycache__',recursive=True)+['.pytest_cache','.mypy_cache','.ruff_cache','htmlcov']]"
