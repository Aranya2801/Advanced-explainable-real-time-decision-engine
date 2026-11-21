"""Stream processor — the real-time runtime.

    bus(raw) → contract validation ─┬─ invalid → quarantine (DB + bus topic)
                                    └─ valid → dedup + event-time windowing (watermark)
       → online features → DecisionService (predict · uncertainty · anomaly · XAI · decide)
       → persistence (Postgres/SQLite, audit chain) + cache (Redis) + bus(decisions)
       → delayed-label resolution → performance / ACI / concept-drift monitors
       → periodic data-drift + data-quality snapshots

Failure behaviour (see docs/failure_modes.md):
* DB unavailable → decisions spooled to ``data/spool/*.jsonl`` and replayed on recovery.
* Model unavailable → explicit HOLD_FOR_REVIEW decisions (never silent defaults).
* Missing features / schema change → contract quarantines, completeness guardrail abstains.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.cache.store import Cache
from decision_engine.config import AppConfig
from decision_engine.database.repository import Repository
from decision_engine.features.online import OnlineFeatureStore
from decision_engine.monitoring.drift import (
    DriftMonitor,
    PageHinkley,
    build_drift_monitor,
    calibration_residual,
)
from decision_engine.monitoring.performance import PerformanceTracker, ResolvedPrediction
from decision_engine.pipeline.service import DecisionService
from decision_engine.preprocessing.windowing import StreamingWindower
from decision_engine.schemas import DecisionRecord
from decision_engine.streaming.bus import EventBus
from decision_engine.utils.logging import event_id_var, get_logger
from decision_engine.utils.timing import GLOBAL_LATENCY
from decision_engine.validation.contracts import RecordValidator
from decision_engine.validation.contracts import _parse_time as parse_time
from decision_engine.validation.quality import StreamingQualityMonitor

log = get_logger(__name__)


class StreamProcessor:
    def __init__(
        self,
        cfg: AppConfig,
        service: DecisionService,
        repo: Repository | None,
        cache: Cache,
        bus: EventBus | None = None,
        warm_windows: pd.DataFrame | None = None,
        spool_dir: Path | None = None,
        persist_events: bool = True,
    ) -> None:
        self.cfg = cfg
        self.service = service
        self.repo = repo
        self.cache = cache
        self.bus = bus
        self.topics = cfg.streaming["bus"]["topics"]
        w = cfg.core["windowing"]
        self.validator = RecordValidator()
        self.windower = StreamingWindower(w["window_minutes"], w["allowed_lateness_minutes"])
        tariff = cfg.policy["tariff"]
        self.online = OnlineFeatureStore(
            service.registry.names(("base", "auxiliary")),
            w["window_minutes"],
            tariff["peak_hours"],
            tariff.get("timezone", "UTC"),
            w["history_windows"],
        )
        self.dq = StreamingQualityMonitor()
        mon = cfg.core["monitoring"]
        b = service.bundle
        self.drift: DriftMonitor | None = None
        if b is not None:
            self.drift = build_drift_monitor(cfg, b, service.registry)
        self.drift_status = "OK"
        self.drift_report: dict[str, Any] = {}
        self.recent_features: deque[dict[str, Any]] = deque(maxlen=int(mon["drift_window"]))
        lam = b.ph_lambda if (b is not None and b.ph_lambda) else mon["page_hinkley_lambda"]
        self.ph = PageHinkley(
            mon["page_hinkley_delta"],
            float(lam),  # type: ignore[arg-type]
            mon["page_hinkley_min_samples"],
            known_mean=0.0,
        )
        self.concept_drift_alarms = 0
        self.perf = PerformanceTracker(b.peak_threshold_kw if b else float("nan"))
        self.pending: dict[str, deque[dict[str, Any]]] = {}
        self.spool_dir = spool_dir or cfg.path("data_dir") / "spool"
        self.persist_events = persist_events
        self._event_buffer: list[dict[str, Any]] = []
        self._last_flush = time.time()
        self.db_healthy = True
        self.counters = {
            "events_in": 0,
            "valid": 0,
            "warning": 0,
            "quarantined": 0,
            "duplicates": 0,
            "late_dropped": 0,
            "windows": 0,
            "decisions": 0,
            "errors": 0,
            "alerts": 0,
            "spooled": 0,
        }
        self._t_start = time.time()
        self._rate: deque[float] = deque(maxlen=200)
        self.last_decisions: dict[str, dict[str, Any]] = {}
        if warm_windows is not None and len(warm_windows):
            self.warm_start(warm_windows)

    # ------------------------------------------------------------------ setup
    def warm_start(self, windows: pd.DataFrame) -> None:
        """Resume from persisted history: fill feature buffers, advance watermarks."""
        self.online.warm_start(windows)
        wmin = self.cfg.window_minutes
        for meter in windows["meter_id"].unique():
            last = self.online.last_window_start(str(meter))
            if last is not None:
                self.windower.resume(str(meter), last + pd.Timedelta(minutes=wmin))
        log.info("warm_start", extra={"meters": int(windows["meter_id"].nunique()), "windows": len(windows)})

    # ------------------------------------------------------------------ hot path
    def process_event(self, rec: dict[str, Any]) -> list[DecisionRecord]:
        t0 = time.perf_counter()
        token = event_id_var.set(str(rec.get("event_id")))
        try:
            self.counters["events_in"] += 1
            self._rate.append(time.time())
            vr = self.validator.validate(rec)
            et = parse_time(rec.get("event_time"))  # None if unparseable (validator quarantines it)
            self.dq.observe(vr.status, vr.errors + vr.warnings, et)
            if not vr.accepted:
                self.counters["quarantined"] += 1
                self._persist(
                    lambda: self.repo.save_quarantine(rec, vr.errors) if self.repo else None,
                    "quarantine",
                    {"rec": rec, "reasons": vr.errors},
                )
                if self.bus is not None:
                    self.bus.publish(self.topics["quarantine"], {**rec, "_reasons": vr.errors}, key=rec.get("meter_id"))
                return []
            self.counters[vr.status] += 1
            status, windows = self.windower.add(rec)
            if status == "duplicate":
                self.counters["duplicates"] += 1
                self.dq.duplicates += 1
                return []
            if status == "late":
                self.counters["late_dropped"] += 1
                self.dq.late_dropped += 1
            if self.persist_events and status == "accepted":
                self._event_buffer.append({**rec, "_status": vr.status})
            GLOBAL_LATENCY.record("stream.ingest_validate_window_ms", (time.perf_counter() - t0) * 1000)
            out = [self.handle_window(w) for w in windows]
            self._maybe_flush()
            return out
        except Exception:
            self.counters["errors"] += 1
            log.exception("event_processing_failed")
            return []
        finally:
            event_id_var.reset(token)

    def handle_window(self, row: dict[str, Any]) -> DecisionRecord:
        t0 = time.perf_counter()
        self.counters["windows"] += 1
        meter = str(row["meter_id"])
        feats = self.online.update(row)
        t_feat = (time.perf_counter() - t0) * 1000
        GLOBAL_LATENCY.record("stream.feature_ms", t_feat)
        self.recent_features.append({**feats, "meter_id": meter})
        if self.drift is not None and self.counters["windows"] % 12 == 0 and len(self.recent_features) >= 36:
            self._update_drift()
        dq_status = self.dq.snapshot()["status"]
        decision = self.service.decide(feats, dq_status=dq_status, drift_status=self.drift_status, stateful=True)
        decision.latency_ms["feature_ms"] = round(t_feat, 3)
        self._resolve_labels(meter, row)
        if decision.prediction.model_version != "unavailable":
            self.pending.setdefault(meter, deque(maxlen=64)).append(
                {
                    "decision_id": decision.decision_id,
                    "window_start": pd.Timestamp(decision.window_start),
                    "p": decision.prediction.peak_probability,
                    "forecast": decision.prediction.forecast_kw,
                    "lo": decision.prediction.interval_low_kw,
                    "hi": decision.prediction.interval_high_kw,
                    "sigma": decision.prediction.difficulty_sigma,
                    "is_peak_tariff": bool(feats.get("is_peak_tariff")),
                }
            )
        self._persist(
            lambda: self.repo.save_decision(decision) if self.repo else None,
            "decision",
            decision.model_dump(mode="json"),
        )
        rec = decision.model_dump(mode="json")
        self.last_decisions[meter] = rec
        self.cache.set(f"decision:latest:{meter}", rec, ttl=3600)
        self.cache.set(
            f"features:latest:{meter}", {k: (str(v) if k == "window_start" else v) for k, v in feats.items()}, ttl=3600
        )
        if self.bus is not None:
            self.bus.publish(self.topics["decisions"], rec, key=meter)
        self.counters["decisions"] += 1
        if decision.risk_score >= self.cfg.core["alerting"]["risk_alert"] or decision.is_anomalous:
            self.counters["alerts"] += 1
        e2e = (time.perf_counter() - t0) * 1000
        GLOBAL_LATENCY.record("stream.window_to_decision_ms", e2e)
        if self.counters["windows"] % 12 == 0:
            snap = self.snapshot()
            self.cache.set("stream:metrics", snap, ttl=600)
            self._persist(lambda: self.repo.save_system_snapshot(snap) if self.repo else None, "system", {})
        return decision

    # ------------------------------------------------------------------ monitoring
    def _update_drift(self) -> None:
        assert self.drift is not None
        cur = pd.DataFrame(list(self.recent_features))
        rep = self.drift.compute(cur)
        self.drift_report = rep
        self.drift_status = rep["overall"]
        if self.counters["windows"] % 72 == 0:
            self._persist(
                lambda: self.repo.save_drift(self.service.model_version, rep) if self.repo else None, "drift", rep
            )
            snap = self.dq.snapshot()
            self._persist(lambda: self.repo.save_dq("stream", snap) if self.repo else None, "dq", snap)
            perf = self.perf.metrics(last_n=2000)
            if perf.get("n", 0) >= 20:
                perf["concept_drift_alarms"] = self.concept_drift_alarms
                perf["page_hinkley_stat"] = self.ph.statistic
                perf["aci_alpha_t"] = self.service.aci.alpha_t if self.service.aci else None
                self._persist(
                    lambda: self.repo.save_metrics(self.service.model_version, "online", perf) if self.repo else None,
                    "metrics",
                    perf,
                )

    def _resolve_labels(self, meter: str, row: dict[str, Any]) -> None:
        pend = self.pending.get(meter)
        b = self.service.bundle
        if not pend or b is None:
            return
        H = self.cfg.horizon
        w = pd.Timedelta(minutes=self.cfg.window_minutes)
        now_ws = pd.Timestamp(row["window_start"])
        buf = self.online.buffers.get(meter, deque())
        series = {pd.Timestamp(r["window_start"]): r["power_mean"] for r in list(buf)[-(H + 70) :]}
        while pend and pend[0]["window_start"] + H * w <= now_ws:
            item = pend.popleft()
            raw_vals = [series.get(item["window_start"] + k * w) for k in range(1, H + 1)]
            vals = [float(v) for v in raw_vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if len(vals) < H // 2:
                continue
            y = float(np.mean(vals))
            y_peak = int(y > b.peak_threshold_kw)
            self.perf.add(
                ResolvedPrediction(
                    item["decision_id"],
                    meter,
                    item["window_start"],
                    b.version,
                    item["p"],
                    item["forecast"],
                    item["lo"],
                    item["hi"],
                    item["sigma"],
                    y,
                    y_peak,
                    item["is_peak_tariff"],
                )
            )
            if self.service.aci is not None:
                self.service.aci.update(y, item["forecast"], item["sigma"], item["lo"], item["hi"])
            if self.ph.update(calibration_residual(item["p"], y_peak)):
                self.concept_drift_alarms += 1
                log.warning("concept_drift_alarm", extra={"meter_id": meter, "alarms": self.concept_drift_alarms})
            self._persist(
                lambda d=item["decision_id"], yy=y, yp=y_peak: (  # type: ignore[misc]
                    self.repo.resolve_outcome(d, yy, yp) if self.repo else None
                ),
                "outcome",
                {"decision_id": item["decision_id"], "y": y, "y_peak": y_peak},
            )

    # ------------------------------------------------------------------ persistence w/ spool
    def _persist(self, fn: Any, kind: str, payload: dict[str, Any]) -> None:
        if self.repo is None:
            return
        try:
            fn()
            if not self.db_healthy:
                self.db_healthy = True
                self.replay_spool()
        except Exception as exc:
            self.db_healthy = False
            self.counters["spooled"] += 1
            self.spool_dir.mkdir(parents=True, exist_ok=True)
            with (self.spool_dir / f"{kind}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
            log.error("persist_failed_spooled", extra={"kind": kind, "error": str(exc)[:200]})

    def replay_spool(self) -> int:
        """Re-apply spooled decisions after the database recovers."""
        if self.repo is None:
            return 0
        n = 0
        p = self.spool_dir / "decision.jsonl"
        if p.exists():
            lines = p.read_text(encoding="utf-8").splitlines()
            p.unlink()
            for line in lines:
                try:
                    self.repo.save_decision(DecisionRecord.model_validate(json.loads(line)))
                    n += 1
                except Exception as exc:
                    log.warning("spool_replay_skip", extra={"error": str(exc)[:200]})
        log.info("spool_replayed", extra={"decisions": n})
        return n

    def _maybe_flush(self, force: bool = False) -> None:
        if not self._event_buffer:
            return
        if force or len(self._event_buffer) >= 200 or time.time() - self._last_flush > 2.0:
            batch, self._event_buffer = self._event_buffer, []
            self._last_flush = time.time()
            self._persist(lambda: self.repo.save_events(batch) if self.repo else None, "events", {"n": len(batch)})

    # ------------------------------------------------------------------ run loops
    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        recent = [t for t in self._rate if now - t <= 10]
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "uptime_s": round(now - self._t_start, 1),
            "counters": dict(self.counters),
            "events_per_sec_10s": len(recent) / 10.0,
            "data_quality": self.dq.snapshot(),
            "drift_status": self.drift_status,
            "drift_top": sorted(self.drift_report.get("features", []), key=lambda r: -(r.get("psi") or 0))[:8],
            "concept_drift_alarms": self.concept_drift_alarms,
            "page_hinkley_stat": self.ph.statistic,
            "aci_alpha_t": self.service.aci.alpha_t if self.service.aci else None,
            "online_performance": self.perf.metrics(last_n=2000),
            "latency": GLOBAL_LATENCY.summary(),
            "model_version": self.service.model_version,
            "db_healthy": self.db_healthy,
            "watermarks": {m: str(self.windower.watermark(m)) for m in self.windower.state},
        }

    def run_records(self, records: Iterable[dict[str, Any]], max_events: int | None = None) -> int:
        n = 0
        for rec in records:
            self.process_event(rec)
            n += 1
            if max_events and n >= max_events:
                break
        self._maybe_flush(force=True)
        snap = self.snapshot()
        self.cache.set("stream:metrics", snap, ttl=600)
        self._persist(lambda: self.repo.save_system_snapshot(snap) if self.repo else None, "system", {})
        return n

    def run_bus(self, stop: Event | None = None, max_events: int | None = None) -> int:
        assert self.bus is not None
        n = 0
        for msg in self.bus.consume([self.topics["raw"]]):
            if stop is not None and stop.is_set():
                break
            if msg is None:
                self._maybe_flush(force=True)
                self.cache.set("stream:metrics", self.snapshot(), ttl=600)
                continue
            self.process_event(msg)
            n += 1
            if n % 100 == 0:
                self.bus.commit()
            if max_events and n >= max_events:
                break
        self._maybe_flush(force=True)
        self.bus.commit()
        return n
