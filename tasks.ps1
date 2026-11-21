<#
.SYNOPSIS
  Windows / PowerShell equivalents of the Makefile targets.
.EXAMPLE
  ./tasks.ps1 setup
  ./tasks.ps1 data
  ./tasks.ps1 train
  ./tasks.ps1 run
  ./tasks.ps1 api        # in one terminal
  ./tasks.ps1 dashboard  # in another
#>
param([Parameter(Position = 0)][string]$Task = "help")
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

switch ($Task) {
  "setup"      { & $py -m pip install --upgrade pip; & $py -m pip install -e ".[all]" }
  "data"       { & $py scripts/download_data.py --dataset synthetic }
  "data-uci"   { & $py scripts/download_data.py --dataset uci }
  "train"      { & $py scripts/train.py }
  "evaluate"   { & $py scripts/evaluate.py }
  "test"       { & $py -m pytest --cov -m "not kafka" }
  "test-fast"  { & $py -m pytest tests/unit -q }
  "lint"       { ruff check src tests scripts research; black --check src tests scripts research }
  "format"     { ruff check --fix src tests scripts research; black src tests scripts research }
  "typecheck"  { mypy }
  "run"        { & $py scripts/run_pipeline.py --mode local --events 3000 --reset }
  "run-live"   { & $py scripts/run_pipeline.py --mode local --realtime --events 0 }
  "api"        { & $py -m decision_engine.cli serve }
  "dashboard"  { & $py -m decision_engine.cli dashboard }
  "research"   { & $py research/experiments/run_all.py }
  "benchmark"  { & $py scripts/benchmark.py --events 3000 }
  "screenshots"{ & $py scripts/capture_screenshots.py }
  "docker-up"  { docker compose up --build -d }
  "docker-down"{ docker compose down }
  "all"        { foreach ($t in "data","train","run","research","benchmark") { & $PSCommandPath $t } }
  default {
    Write-Host "Tasks: setup data data-uci train evaluate test test-fast lint format typecheck run run-live api dashboard research benchmark screenshots docker-up docker-down all"
  }
}
