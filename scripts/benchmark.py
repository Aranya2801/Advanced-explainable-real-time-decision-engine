"""Reproducible performance benchmark.

Measures (on the current machine; results are written with hardware info):
  event ingestion (validate + dedup + window), online feature computation, model inference,
  explanation, decision, API latency, end-to-end window->decision latency, events/sec with and
  without per-decision explanations, memory (RSS) and CPU utilisation.

    python scripts/benchmark.py --events 3000
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

import _bootstrap  # noqa: F401
from decision_engine.cache.store import MemoryCache
from decision_engine.config import get_config
from decision_engine.database.repository import Repository
from decision_engine.ingestion.lakehouse import Lakehouse
from decision_engine.models.registry import ModelRegistry
from decision_engine.pipeline.processor import StreamProcessor
from decision_engine.pipeline.service import DecisionService
from decision_engine.preprocessing.windowing import StreamingWindower
from decision_engine.simulator.generator import SimulatorConfig, SyntheticEventGenerator
from decision_engine.utils.timing import GLOBAL_LATENCY, LatencyRecorder
from decision_engine.validation.contracts import RecordValidator


def pct(a: list[float]) -> dict[str, float]:
    x = np.asarray(a, float)
    return {
        "n": len(x),
        "mean_ms": float(x.mean()),
        "p50_ms": float(np.percentile(x, 50)),
        "p95_ms": float(np.percentile(x, 95)),
        "p99_ms": float(np.percentile(x, 99)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=3000)
    ap.add_argument("--api-requests", type=int, default=200)
    a = ap.parse_args()
    cfg = get_config()
    bundle = ModelRegistry(cfg.path("models_dir")).load_champion()
    if bundle is None:
        raise SystemExit("train a model first (make train)")
    lh = Lakehouse(cfg)
    windows = lh.read("processed", "windows")
    start = windows["window_start"].max() + pd.Timedelta(minutes=5)
    sim = SyntheticEventGenerator(SimulatorConfig.from_dict(cfg.streaming["simulator"]))
    events = list(sim.stream(start.to_pydatetime(), max_events=a.events, realtime=False))
    proc_ps = psutil.Process(os.getpid())
    out: dict = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
        },
        "events": len(events),
        "model_version": bundle.version,
    }

    # 1. ingestion: validation + dedup + windowing only
    v, w = RecordValidator(), StreamingWindower(cfg.window_minutes, cfg.core["windowing"]["allowed_lateness_minutes"])
    lat = []
    for r in events:
        t = time.perf_counter()
        if v.validate(r).accepted:
            w.add(r)
        lat.append((time.perf_counter() - t) * 1000)
    out["event_ingestion"] = pct(lat)

    # 2. full pipeline with and without explanations (persisting to a temp SQLite DB)
    for explain in (True, False):
        GLOBAL_LATENCY.reset()
        with tempfile.TemporaryDirectory() as td:
            repo = Repository(f"sqlite:///{Path(td).as_posix()}/bench.db")
            repo.create_all()
            svc = DecisionService(cfg, bundle, explain=explain)
            proc = StreamProcessor(cfg, svc, repo, MemoryCache(), warm_windows=windows, spool_dir=Path(td) / "spool")
            proc_ps.cpu_percent(None)
            rss0 = proc_ps.memory_info().rss
            t0 = time.perf_counter()
            proc.run_records(events)
            el = time.perf_counter() - t0
            cpu = proc_ps.cpu_percent(None)
            key = "pipeline_with_xai" if explain else "pipeline_without_xai"
            out[key] = {
                "seconds": el,
                "events_per_sec": len(events) / el,
                "windows": proc.counters["windows"],
                "decisions_per_sec": proc.counters["decisions"] / el,
                "cpu_percent": cpu,
                "rss_mb": proc_ps.memory_info().rss / 2**20,
                "rss_delta_mb": (proc_ps.memory_info().rss - rss0) / 2**20,
                "stages": GLOBAL_LATENCY.summary(),
            }
            repo.engine.dispose()

    # 3. model inference (single row and batch)
    X = lh.read("features", "features").tail(2000)
    X = pd.concat([X, bundle.anomaly.feature_block(X)], axis=1)
    rec = LatencyRecorder()
    for i in range(300):
        with rec.track("single_row_predict"):
            bundle.predict(X.iloc[[i]])
    t = time.perf_counter()
    bundle.predict(X)
    batch_s = time.perf_counter() - t
    out["model_inference"] = {**rec.summary()["single_row_predict"], "batch_rows_per_sec": len(X) / batch_s}

    # 4. API latency (in-process ASGI client: excludes network, includes full FastAPI stack)
    from fastapi.testclient import TestClient

    from decision_engine.api.app import create_app
    from decision_engine.api.state import AppState

    with tempfile.TemporaryDirectory() as td:
        repo = Repository(f"sqlite:///{Path(td).as_posix()}/api.db")
        repo.create_all()
        state = AppState.build(cfg, repo=repo, bundle=bundle)
        client = TestClient(create_app(state))
        feats = {k: (None if pd.isna(val) else float(val)) for k, val in X.iloc[-1][bundle.feature_names].items()}
        body = {"meter_id": "meter-001", "features": feats, "explain": True}
        res: dict[str, list[float]] = {
            "GET /api/v1/health": [],
            "POST /api/v1/predict": [],
            "POST /api/v1/decision": [],
        }
        for _ in range(a.api_requests):
            for route in res:
                method, path = route.split(" ")
                t = time.perf_counter()
                r = client.get(path) if method == "GET" else client.post(path, json=body)
                res[route].append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200, r.text
        out["api_latency"] = {k: pct(vv) for k, vv in res.items()}

    dest = cfg.path("results_dir") / "performance_benchmark.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("event_ingestion", "model_inference", "api_latency")}, indent=1))
    for k in ("pipeline_with_xai", "pipeline_without_xai"):
        s = out[k]
        print(
            k,
            f"{s['events_per_sec']:.0f} ev/s",
            f"{s['decisions_per_sec']:.1f} dec/s",
            "window->decision p50",
            f"{s['stages']['stream.window_to_decision_ms']['p50_ms']:.1f} ms",
        )
    print(f"written: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
