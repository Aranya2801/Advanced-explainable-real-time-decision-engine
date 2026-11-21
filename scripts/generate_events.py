"""Synthetic event generator front-end.

python scripts/generate_events.py --out events.jsonl --events 5000      # to a file
python scripts/generate_events.py --kafka --events 0                    # live to Kafka (infinite)
python scripts/generate_events.py --stdout --events 20                  # inspect
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

import _bootstrap  # noqa: F401
from decision_engine.cli import _simulator
from decision_engine.cli import main as cli_main
from decision_engine.config import get_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=1000, help="0 = infinite (kafka mode)")
    ap.add_argument("--out", help="write JSON lines to this file")
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--kafka", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    a = ap.parse_args()
    if a.kafka:
        return cli_main(["produce", "--events", str(a.events)])
    cfg = get_config()
    sim = _simulator(cfg)
    start = pd.Timestamp(cfg.streaming["simulator"]["start_time"])
    fh = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout  # noqa: SIM115
    try:
        for rec in sim.stream(start.to_pydatetime(), max_events=a.events or None, realtime=a.realtime):
            fh.write(json.dumps(rec) + "\n")
    finally:
        if a.out:
            fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
