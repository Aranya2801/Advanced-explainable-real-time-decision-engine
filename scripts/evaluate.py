"""Evaluate the registered champion on the temporal hold-out split."""

import _bootstrap  # noqa: F401
from decision_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate"]))
