"""Capture dashboard screenshots into docs/images/ (project-generated, no third-party media).

Requires: ``pip install playwright`` and a Chromium/Chrome browser
(``python -m playwright install chromium`` or an installed Google Chrome).
Run the pipeline first (``make run``) so the dashboard has data.
"""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ("☀️ Today", "01_today_daily_mode"),
    ("📊 Executive Overview", "02_executive_overview"),
    ("⚡ Real-Time Monitoring", "03_realtime_monitoring"),
    ("🔍 Explainability", "04_explainability"),
    ("📈 Analytics", "05_analytics"),
    ("🧪 Data Quality", "06_data_quality"),
    ("🧠 Model Monitoring", "07_model_monitoring"),
    ("🗂️ Decision History", "08_decision_history"),
    ("🛰️ Observability", "09_observability"),
]


def wait_http(url: str, timeout: float = 90) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3):  # nosec B310 - localhost
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8599)
    ap.add_argument("--channel", default=os.getenv("PLAYWRIGHT_CHANNEL", "chrome"))
    a = ap.parse_args()
    out = ROOT / "docs" / "images"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen(  # nosec B603
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "src/decision_engine/dashboard/app.py"),
            "--server.port",
            str(a.port),
            "--server.headless",
            "true",
            "--theme.base",
            "light",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        from playwright.sync_api import sync_playwright

        wait_http(f"http://localhost:{a.port}/_stcore/health")
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel=a.channel)
            except Exception:
                browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
            page.goto(f"http://localhost:{a.port}", wait_until="networkidle")
            page.wait_for_timeout(6000)
            for label, name in PAGES:
                page.get_by_text(label, exact=True).first.click()
                page.wait_for_timeout(5000)
                page.screenshot(path=str(out / f"{name}.png"), full_page=True)
                print("captured", name)
            browser.close()
    finally:
        proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
