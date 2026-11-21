"""Download / prepare datasets.

* ``--dataset synthetic`` (default): generate the labelled synthetic history and build
  all lakehouse layers. No network needed.
* ``--dataset uci``: download the UCI "Individual Household Electric Power Consumption"
  dataset (CC BY 4.0) into ``data/external/`` — the file is NOT committed to git — and
  build the lakehouse from it.

Usage:
    python scripts/download_data.py                 # synthetic
    python scripts/download_data.py --dataset uci   # public real-world data
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
from decision_engine.cli import main as cli_main
from decision_engine.config import PROJECT_ROOT

UCI_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
UCI_DOI = "https://doi.org/10.24432/C58K54"
DEST = PROJECT_ROOT / "data" / "external" / "household_power_consumption.zip"


def download_uci(dest: Path = DEST, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"already present: {dest}")
        return dest
    print(
        f"Downloading UCI dataset (CC BY 4.0, ~20 MB) from\n  {UCI_URL}\nCitation: Hebrail, G. & Berard, A. "
        f"(2006). Individual Household Electric Power Consumption. UCI ML Repository. {UCI_DOI}"
    )
    if not UCI_URL.startswith("https://"):
        raise ValueError("refusing non-https download")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(UCI_URL, timeout=120) as r, tmp.open("wb") as fh:  # nosec B310 - https constant
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    (dest.parent / "household_power_consumption.sha256").write_text(sha + "\n")
    print(f"saved {dest} sha256={sha}")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["synthetic", "uci"], default="synthetic")
    ap.add_argument("--days", type=int, default=None, help="synthetic history length")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.dataset == "uci":
        try:
            path = download_uci(force=a.force)
        except Exception as exc:  # network / proxy restrictions
            print(f"Download failed: {exc}\nDownload manually from {UCI_URL} and place it at {DEST}", file=sys.stderr)
            return 2
        return cli_main(["data", "--source", "uci", "--uci-path", str(path)])
    args = ["data", "--source", "synthetic"] + (["--days", str(a.days)] if a.days else [])
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
