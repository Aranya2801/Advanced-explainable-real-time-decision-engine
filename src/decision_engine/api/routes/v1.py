"""Versioned REST endpoints (``/api/v1``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Security
from fastapi.security import APIKeyHeader

from decision_engine import __version__
from decision_engine.api.schemas import (
    DecisionRequest,
    EventBatch,
    ExplainResponse,
    HealthResponse,
    IngestResponse,
    PredictionResponse,
)
from decision_engine.api.state import AppState
from decision_engine.models.registry import ModelRegistry
from decision_engine.schemas import DecisionRecord
from decision_engine.utils.timing import GLOBAL_LATENCY
from decision_engine.validation.contracts import RecordValidator

router = APIRouter(prefix="/api/v1")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.de
    return state


def require_key(request: Request, key: str | None = Security(api_key_header)) -> None:
    st = get_state(request)
    expected = st.cfg.settings.api_key
    if (st.cfg.core["api"].get("require_api_key") or expected) and (not expected or key != expected):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _nan_to_none(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


def _resolve_features(st: AppState, req: DecisionRequest) -> dict[str, Any]:
    if req.features is not None:
        feats: dict[str, Any] = dict(req.features)
        feats["meter_id"] = req.meter_id
        feats["window_start"] = req.window_start or pd.Timestamp.now(tz="UTC").floor("5min").isoformat()
        missing = [f for f in (st.bundle.feature_names if st.bundle else []) if f not in feats]
        if st.bundle and len(missing) > len(st.bundle.feature_names) * 0.5:
            raise HTTPException(422, detail={"error": "too many missing features", "missing": missing[:20]})
        return feats
    latest = st.latest_features(req.meter_id)
    if latest is None:
        raise HTTPException(
            404,
            detail=f"no online features for meter '{req.meter_id}'; send events first "
            "or provide an explicit feature vector",
        )
    return dict(latest)


def _decide(st: AppState, req: DecisionRequest, explain: bool) -> DecisionRecord:
    feats = _resolve_features(st, req)
    drift = "OK"
    dq = "OK"
    snap = st.cache.get("stream:metrics")
    if snap:
        drift = snap.get("drift_status", "OK")
        dq = snap.get("data_quality", {}).get("status", "OK")
    with GLOBAL_LATENCY.track("api.decision_service_ms"):
        return st.service.decide(feats, dq_status=dq, drift_status=drift, stateful=False, commit=False, explain=explain)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(st: AppState = Depends(get_state)) -> HealthResponse:
    comps: dict[str, Any] = {
        "database": {"ok": bool(st.repo and st.repo.ping()), "url_scheme": st.cfg.settings.database_url.split(":")[0]},
        "cache": {"ok": st.cache.ping(), "backend": type(st.cache).__name__},
        "model": {"ok": st.bundle is not None, "version": st.service.model_version},
        "bus": {"backend": st.cfg.bus_backend, "connected": st.bus is not None or st.cfg.bus_backend == "memory"},
        "embedded_processor": st.processor is not None,
    }
    ok = comps["database"]["ok"] and comps["model"]["ok"]
    return HealthResponse(
        status="ok" if ok else "degraded",
        version=__version__,
        environment=st.cfg.settings.environment,
        components=comps,
    )


@router.post("/predict", response_model=PredictionResponse, tags=["inference"], dependencies=[Depends(require_key)])
def predict(req: DecisionRequest, st: AppState = Depends(get_state)) -> PredictionResponse:
    if st.bundle is None:
        raise HTTPException(503, "model unavailable")
    d = _decide(st, req, explain=False)
    p = d.prediction
    return PredictionResponse(
        meter_id=d.meter_id,
        model_version=p.model_version,
        peak_probability=p.peak_probability,
        forecast_kw=p.forecast_kw,
        interval_low_kw=p.interval_low_kw,
        interval_high_kw=p.interval_high_kw,
        conformal_set=p.conformal_set,
        ensemble_std=p.ensemble_std,
        anomaly_score=d.anomaly_score,
        feature_version=d.feature_version,
    )


@router.post("/decision", tags=["inference"], dependencies=[Depends(require_key)])
def decision(req: DecisionRequest, st: AppState = Depends(get_state)) -> dict[str, Any]:
    d = _decide(st, req, explain=req.explain)
    if req.persist and st.repo is not None:
        st.repo.save_decision(d)
    out: dict[str, Any] = _nan_to_none(d.model_dump(mode="json"))
    return out


@router.post("/explain", response_model=ExplainResponse, tags=["explainability"], dependencies=[Depends(require_key)])
def explain(req: DecisionRequest, st: AppState = Depends(get_state)) -> ExplainResponse:
    if st.bundle is None:
        raise HTTPException(503, "model unavailable")
    d = _decide(st, req, explain=True)
    X = pd.DataFrame([{**d.features, "meter_id": d.meter_id}])
    le = st.bundle.explainer.explain_row(X)
    gi = st.bundle.global_importance.head(15).to_dict("records")
    return ExplainResponse(
        meter_id=d.meter_id,
        model_version=d.model_version,
        output_space=le.output_space,
        base_value=le.base_value,
        raw_output=le.raw_output,
        additivity_error=le.additivity_error,
        local_shap=le.shap_values,
        top_factors=[t.model_dump() for t in d.top_factors],
        counterfactuals=[c.model_dump() for c in d.counterfactuals],
        historical_evidence=d.historical_evidence.model_dump() if d.historical_evidence else None,
        global_importance=gi,
    )


@router.get("/model/info", tags=["model"])
def model_info(st: AppState = Depends(get_state)) -> dict[str, Any]:
    b = st.bundle
    if b is None:
        raise HTTPException(503, "model unavailable")
    return _nan_to_none(
        {
            "version": b.version,
            "created_at": b.created_at,
            "classifier": b.classifier_name,
            "n_features": len(b.feature_names),
            "feature_names": b.feature_names,
            "feature_version": b.feature_version,
            "dataset_fingerprint": b.dataset_fingerprint,
            "config_fingerprint": b.config_fingerprint,
            "peak_threshold_kw": b.peak_threshold_kw,
            "decision_threshold": b.decision_threshold,
            "conformal_alpha": b.conformal_reg.alpha,
            "ensemble_members": len(b.members),
            "anomaly_detectors": b.anomaly.detectors,
            "policy_version": st.service.policy.version,
            "registry": ModelRegistry(st.cfg.path("models_dir")).versions(),
        }
    )


@router.get("/model/performance", tags=["model"])
def model_performance(st: AppState = Depends(get_state)) -> dict[str, Any]:
    if st.bundle is None:
        raise HTTPException(503, "model unavailable")
    online: Any = None
    if st.repo is not None:
        df = st.repo.frame("model_metrics", limit=1, order_col="computed_at")
        if len(df):
            online = df.iloc[0]["metrics"]
    snap = st.cache.get("stream:metrics")
    if online is None and snap:
        online = snap.get("online_performance")
    return _nan_to_none(
        {"model_version": st.bundle.version, "offline_test": st.bundle.metrics.get("test"), "online": online}
    )


@router.get("/drift", tags=["monitoring"])
def drift(st: AppState = Depends(get_state)) -> dict[str, Any]:
    snap = st.cache.get("stream:metrics") or {}
    report: Any = None
    if st.repo is not None:
        df = st.repo.frame("drift_metrics", limit=1, order_col="computed_at")
        if len(df):
            report = df.iloc[0]["report"]
    return _nan_to_none(
        {
            "status": snap.get("drift_status", report["overall"] if report else "UNKNOWN"),
            "concept_drift_alarms": snap.get("concept_drift_alarms"),
            "page_hinkley_stat": snap.get("page_hinkley_stat"),
            "aci_alpha_t": snap.get("aci_alpha_t"),
            "latest_report": report,
        }
    )


@router.get("/anomalies", tags=["monitoring"])
def anomalies(limit: int = Query(100, ge=1, le=5000), st: AppState = Depends(get_state)) -> list[dict[str, Any]]:
    if st.repo is None:
        raise HTTPException(503, "database unavailable")
    df = st.repo.frame("anomalies", limit=limit, order_col="window_start")
    out: list[dict[str, Any]] = _nan_to_none(json.loads(df.to_json(orient="records", date_format="iso")))
    return out


@router.get("/events", tags=["data"])
def events(
    meter_id: str | None = None, limit: int = Query(100, ge=1, le=5000), st: AppState = Depends(get_state)
) -> list[dict[str, Any]]:
    if st.repo is None:
        raise HTTPException(503, "database unavailable")
    df = st.repo.frame(
        "events", limit=limit, order_col="event_time", where={"meter_id": meter_id} if meter_id else None
    )
    return [dict(p) for p in df["payload"]] if len(df) else []


@router.post(
    "/events", response_model=IngestResponse, status_code=202, tags=["data"], dependencies=[Depends(require_key)]
)
def ingest(batch: EventBatch, st: AppState = Depends(get_state)) -> IngestResponse:
    """Ingest readings from your own meter / integration. Kafka if configured, else embedded processor."""
    v = RecordValidator()
    recs = [e.to_record() for e in batch.events]
    statuses = [v.validate(r) for r in recs]
    accepted = sum(s.accepted for s in statuses)
    if st.bus is not None:
        topic = st.cfg.streaming["bus"]["topics"]["raw"]
        for r in recs:
            st.bus.publish(topic, r, key=r["meter_id"])
        st.bus.flush()
        return IngestResponse(accepted=accepted, quarantined=len(recs) - accepted, published_to=f"kafka:{topic}")
    if st.processor is not None:
        n_dec = sum(len(st.processor.process_event(r)) for r in recs)
        st.processor._maybe_flush(force=True)
        st.cache.set("stream:metrics", st.processor.snapshot(), ttl=600)
        return IngestResponse(
            accepted=accepted, quarantined=len(recs) - accepted, published_to="embedded-processor", decisions=n_dec
        )
    raise HTTPException(503, "no ingestion backend: set BUS_BACKEND=kafka or EMBEDDED_PROCESSOR=1")


@router.get("/decisions", tags=["audit"])
def decisions(
    meter_id: str | None = None,
    action: str | None = None,
    limit: int = Query(100, ge=1, le=5000),
    st: AppState = Depends(get_state),
) -> list[dict[str, Any]]:
    if st.repo is None:
        raise HTTPException(503, "database unavailable")
    where: dict[str, Any] = {}
    if meter_id:
        where["meter_id"] = meter_id
    if action:
        where["action"] = action
    df = st.repo.frame("decisions", limit=limit, order_col="window_start", where=where)
    cols = [
        "decision_id",
        "meter_id",
        "window_start",
        "decision",
        "action",
        "risk_score",
        "risk_level",
        "confidence",
        "anomaly_score",
        "model_version",
        "policy_version",
    ]
    out: list[dict[str, Any]] = json.loads(df[cols].to_json(orient="records", date_format="iso")) if len(df) else []
    return out


@router.get("/decisions/{decision_id}", tags=["audit"])
def decision_detail(decision_id: str, st: AppState = Depends(get_state)) -> dict[str, Any]:
    """Answer: *why did the system make this decision at this exact time?*"""
    if st.repo is None:
        raise HTTPException(503, "database unavailable")
    rec = st.repo.get_decision(decision_id)
    if rec is None:
        raise HTTPException(404, "decision not found")
    return _nan_to_none({"decision": rec, "audit_trail": st.repo.audit_trail(decision_id)})


@router.get("/audit/verify", tags=["audit"])
def audit_verify(st: AppState = Depends(get_state)) -> dict[str, Any]:
    if st.repo is None:
        raise HTTPException(503, "database unavailable")
    return st.repo.verify_audit_chain()


@router.get("/stream/status", tags=["monitoring"])
def stream_status(st: AppState = Depends(get_state)) -> dict[str, Any]:
    snap = st.cache.get("stream:metrics")
    if snap is None and st.processor is not None:
        snap = st.processor.snapshot()
    if snap is None and st.repo is not None:
        snap = st.repo.latest_system_snapshot()
    return _nan_to_none(snap or {"status": "no stream metrics yet"})


@router.get("/metrics", tags=["system"])
def metrics_json(st: AppState = Depends(get_state)) -> dict[str, Any]:
    return _nan_to_none(
        {
            "latency": GLOBAL_LATENCY.summary(),
            "db_counts": st.repo.counts() if st.repo else None,
            "stream": st.cache.get("stream:metrics"),
        }
    )


def load_research_summary(results_dir: Path) -> dict[str, Any]:
    p = results_dir / "training_report.json"
    return json.loads(p.read_text()) if p.exists() else {}
