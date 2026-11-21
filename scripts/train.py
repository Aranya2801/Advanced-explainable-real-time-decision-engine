"""Benchmark models (walk-forward), train + calibrate the champion, register it (MLflow if available)."""

import _bootstrap  # noqa: F401
from decision_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train"]))
