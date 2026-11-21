"""Command-line interface: ``decision-engine <command>`` (also used by scripts/ and Make)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from decision_engine.config import PROJECT_ROOT, get_config
from decision_engine.utils.logging import configure_logging, get_logger

log = get_logger("cli")


def cmd_data(args: argparse.Namespace) -> int:
    from decision_engine.ingestion.lakehouse import Lakehouse

    cfg = get_config()
    lh = Lakehouse(cfg)
    source = args.source or cfg.core["dataset"]["source"]
    if source == "uci":
        path = Path(args.uci_path or cfg.path("data_dir") / "external" / "household_power_consumption.zip")
        if not path.exists():
            print(f"UCI file not found at {path}. Run: python scripts/download_data.py --dataset uci", file=sys.stderr)
            return 2
        info = lh.ingest_uci(path)
    else:
        info = lh.ingest_synthetic(args.days)
    report = lh.build()
    print(
        json.dumps(
            {"ingest": info, "build": {k: v for k, v in report.items() if k != "data_quality"}}, indent=2, default=str
        )
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from decision_engine.ingestion.lakehouse import Lakehouse
    from decision_engine.models.training import run_training

    cfg = get_config()
    lh = Lakehouse(cfg)
    table = lh.read("features", "features")
    truth_p = lh.layer_path("simulated", "truth")
    truth = pd.read_parquet(truth_p) if truth_p.exists() and table["meter_id"].str.startswith("meter-").any() else None
    res = run_training(cfg, table, truth, cfg.path("results_dir"))
    t = res.report["test"]
    print(
        json.dumps(
            {
                "model_version": res.bundle.version,
                "classifier": res.bundle.classifier_name,
                "promoted": res.promoted,
                "test_pr_auc": t["classification_calibrated"]["pr_auc"],
                "test_ece": t["classification_calibrated"]["ece"],
                "test_mae_kw": t["regression"]["mae"],
                "aci_coverage": t["interval_adaptive_conformal"]["coverage"],
            },
            indent=2,
        )
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from decision_engine.ingestion.lakehouse import Lakehouse
    from decision_engine.models.datasets import temporal_split
    from decision_engine.models.registry import ModelRegistry
    from decision_engine.models.training import add_anomaly_features, evaluate

    cfg = get_config()
    bundle = ModelRegistry(cfg.path("models_dir")).load_champion()
    if bundle is None:
        print("No champion model. Run `make train` first.", file=sys.stderr)
        return 2
    lh = Lakehouse(cfg)
    table = lh.read("features", "features")
    sc = cfg.core["split"]
    split = temporal_split(
        table,
        sc["test_fraction"],
        sc["calibration_fraction"],
        sc["embargo_windows"],
        cfg.window_minutes,
        cfg.core["target"]["peak_quantile"],
    )
    split.test = add_anomaly_features(split.test, bundle.anomaly)
    tp = lh.layer_path("simulated", "truth")
    truth = pd.read_parquet(tp) if tp.exists() else None
    rep = evaluate(bundle, split, cfg, truth)
    out = cfg.path("results_dir") / "evaluation_report.json"
    out.write_text(json.dumps({"model_version": bundle.version, **rep}, indent=2, default=str))
    print(json.dumps(rep["test"]["classification_calibrated"], indent=2))
    print(f"written: {out}")
    return 0


def _processor(cfg: Any, persist: bool = True, bus: Any = None) -> Any:
    from decision_engine.cache.store import build_cache
    from decision_engine.database.repository import Repository
    from decision_engine.ingestion.lakehouse import Lakehouse
    from decision_engine.models.registry import ModelRegistry
    from decision_engine.pipeline.processor import StreamProcessor
    from decision_engine.pipeline.service import DecisionService

    bundle = ModelRegistry(cfg.path("models_dir")).load_champion()
    if bundle is None:
        log.error("no_champion_model: decisions will be HOLD_FOR_REVIEW until a model is trained")
    repo = None
    if persist:
        repo = Repository(cfg.settings.database_url)
        repo.create_all()
        if bundle is not None:
            repo.save_model_version(
                bundle.version, bundle.classifier_name, "champion", {"metrics": bundle.metrics.get("test", {})}
            )
    lh = Lakehouse(cfg)
    windows = lh.read("processed", "windows") if lh.layer_path("processed", "windows").exists() else None
    return (
        StreamProcessor(
            cfg, DecisionService(cfg, bundle), repo, build_cache(cfg.settings.redis_url), bus=bus, warm_windows=windows
        ),
        windows,
    )


def _simulator(cfg: Any) -> Any:
    from decision_engine.simulator.generator import SimulatorConfig, SyntheticEventGenerator

    sc = dict(cfg.streaming["simulator"])
    if os.getenv("EVENTS_PER_SECOND"):
        sc["events_per_second"] = float(os.environ["EVENTS_PER_SECOND"])
    return SyntheticEventGenerator(SimulatorConfig.from_dict(sc))


def cmd_run(args: argparse.Namespace) -> int:
    """Local all-in-one: simulator -> processor -> DB (no Kafka needed)."""
    cfg = get_config()
    if args.reset:
        url = cfg.settings.database_url
        if url.startswith("sqlite:///"):
            for suffix in ("", "-wal", "-shm"):
                Path(url.removeprefix("sqlite:///") + suffix).unlink(missing_ok=True)
        shutil.rmtree(cfg.path("data_dir") / "spool", ignore_errors=True)
    proc, windows = _processor(cfg)
    sim = _simulator(cfg)
    start = (
        windows["window_start"].max() + pd.Timedelta(minutes=cfg.window_minutes)
        if windows is not None
        else pd.Timestamp(cfg.streaming["simulator"]["start_time"])
    )
    max_events = args.events or None
    log.info("local_pipeline_start", extra={"start": str(start), "max_events": max_events, "realtime": args.realtime})
    t0 = time.time()
    n = proc.run_records(sim.stream(start.to_pydatetime(), max_events=max_events, realtime=args.realtime))
    print(
        json.dumps(
            {
                "events": n,
                "seconds": round(time.time() - t0, 1),
                "counters": proc.counters,
                "drift_status": proc.drift_status,
            },
            indent=2,
        )
    )
    return 0


def cmd_produce(args: argparse.Namespace) -> int:
    """Synthetic producer -> Kafka raw topic."""
    from decision_engine.streaming.bus import build_bus

    cfg = get_config()
    from decision_engine.ingestion.lakehouse import Lakehouse

    lh = Lakehouse(cfg)
    p = lh.layer_path("processed", "windows")
    start = (
        (pd.read_parquet(p, columns=["window_start"])["window_start"].max() + pd.Timedelta(minutes=cfg.window_minutes))
        if p.exists()
        else pd.Timestamp(cfg.streaming["simulator"]["start_time"])
    )
    bus = build_bus("kafka", cfg.settings.kafka_bootstrap_servers, "producer")
    topic = cfg.streaming["bus"]["topics"]["raw"]
    stream = _simulator(cfg).stream(start.to_pydatetime(), max_events=args.events or None, realtime=True)
    for n, rec in enumerate(stream, start=1):
        bus.publish(topic, rec, key=rec["meter_id"])
        if n % 500 == 0:
            log.info("produced", extra={"events": n})
    bus.flush()
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    """Kafka consumer worker (stream processor)."""
    from decision_engine.streaming.bus import build_bus

    cfg = get_config()
    bus = build_bus("kafka", cfg.settings.kafka_bootstrap_servers, cfg.streaming["bus"]["consumer_group"])
    proc, _ = _processor(cfg, bus=bus)
    stop = threading.Event()
    try:
        proc.run_bus(stop, max_events=args.events or None)
    except KeyboardInterrupt:
        stop.set()
    finally:
        bus.close()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("decision_engine.api.app:app", host=args.host, port=args.port, log_level="warning")  # nosec B104
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    import subprocess  # nosec B404

    app = PROJECT_ROOT / "src" / "decision_engine" / "dashboard" / "app.py"
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),  # nosec B603
            "--server.port",
            str(args.port),
            "--server.headless",
            "true",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    cfg = get_config()
    configure_logging("cli", cfg.settings.log_level, cfg.settings.log_json)
    ap = argparse.ArgumentParser(prog="decision-engine", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data", help="ingest + build lakehouse layers")
    p.add_argument("--source", choices=["synthetic", "uci"])
    p.add_argument("--days", type=int)
    p.add_argument("--uci-path")
    p.set_defaults(fn=cmd_data)
    sub.add_parser("train", help="benchmark, train, calibrate, register").set_defaults(fn=cmd_train)
    sub.add_parser("evaluate", help="evaluate champion on hold-out").set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("run", help="local simulator -> processor -> DB")
    p.add_argument("--events", type=int, default=0)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("produce", help="simulator -> Kafka")
    p.add_argument("--events", type=int, default=0)
    p.set_defaults(fn=cmd_produce)
    p = sub.add_parser("worker", help="Kafka -> processor -> DB")
    p.add_argument("--events", type=int, default=0)
    p.set_defaults(fn=cmd_worker)
    p = sub.add_parser("serve", help="REST API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("dashboard", help="Streamlit dashboard")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(fn=cmd_dashboard)
    args = ap.parse_args(argv)
    rc: int = args.fn(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
