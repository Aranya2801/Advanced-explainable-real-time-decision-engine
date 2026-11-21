"""Run the real-time pipeline.

python scripts/run_pipeline.py --mode local --events 3000            # simulator -> processor -> DB
python scripts/run_pipeline.py --mode local --realtime --events 0    # live, forever (Ctrl+C)
python scripts/run_pipeline.py --mode worker                         # Kafka consumer
python scripts/run_pipeline.py --mode producer                       # simulator -> Kafka
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from decision_engine.cli import main as cli_main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["local", "worker", "producer"], default="local")
    ap.add_argument("--events", type=int, default=3000)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--reset", action="store_true", help="clear the local SQLite DB first")
    a = ap.parse_args()
    if a.mode == "worker":
        return cli_main(["worker", "--events", str(a.events)])
    if a.mode == "producer":
        return cli_main(["produce", "--events", str(a.events)])
    args = (
        ["run", "--events", str(a.events)] + (["--realtime"] if a.realtime else []) + (["--reset"] if a.reset else [])
    )
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
