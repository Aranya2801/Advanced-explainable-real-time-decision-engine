"""Repository: all persistence goes through here (no SQL in services or UI)."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, desc, func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from decision_engine.database.models import (
    AnomalyRow,
    AuditLogRow,
    Base,
    DataQualityRow,
    DecisionRow,
    DriftMetricRow,
    EventRow,
    ExplanationRow,
    FeatureRow,
    ModelMetricRow,
    ModelVersionRow,
    PredictionRow,
    QuarantineRow,
    SystemMetricRow,
)
from decision_engine.schemas import DecisionRecord
from decision_engine.utils.logging import get_logger

log = get_logger(__name__)
GENESIS = "0" * 64


def _ts(v: Any) -> datetime | None:
    if v is None:
        return None
    t = pd.Timestamp(v)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.floor("us").to_pydatetime()


def _clean(obj: Any) -> Any:
    """JSON-safe copy (NaN -> None) so Postgres JSON accepts the payload."""
    return json.loads(json.dumps(obj, default=str).replace("NaN", "null"))


class Repository:
    def __init__(self, url: str, echo: bool = False) -> None:
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"echo": echo, "pool_pre_ping": True, "future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        self.url = url
        self.engine: Engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            with self.engine.connect() as c:
                c.execute(text("PRAGMA journal_mode=WAL"))
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        self._audit_lock = threading.Lock()

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as c:
                c.execute(text("SELECT 1"))
            return True
        except OperationalError:
            return False

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self.Session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ---------------------------------------------------------------- writes
    def save_events(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        with self.session() as s:
            ids = {e["event_id"] for e in events}
            existing = set(s.scalars(select(EventRow.event_id).where(EventRow.event_id.in_(ids))))
            for e in events:
                if e["event_id"] in existing:
                    continue
                existing.add(e["event_id"])
                s.add(
                    EventRow(
                        event_id=e["event_id"],
                        meter_id=e["meter_id"],
                        event_time=_ts(e["event_time"]),
                        ingest_time=_ts(e.get("ingest_time")),
                        status=e.get("_status", "valid"),
                        payload=_clean({k: v for k, v in e.items() if not k.startswith("_")}),
                    )
                )

    def save_quarantine(self, rec: dict[str, Any], reasons: list[str]) -> None:
        with self.session() as s:
            s.add(
                QuarantineRow(
                    event_id=rec.get("event_id"),
                    meter_id=rec.get("meter_id"),
                    reasons=";".join(reasons),
                    payload=_clean(rec),
                )
            )

    def save_decision(self, d: DecisionRecord) -> None:
        rec = _clean(d.model_dump(mode="json"))
        ws = _ts(d.window_start)
        with self.session() as s:
            exists = s.scalar(
                select(func.count())
                .select_from(FeatureRow)
                .where(
                    FeatureRow.meter_id == d.meter_id,
                    FeatureRow.window_start == ws,
                    FeatureRow.feature_version == d.feature_version,
                )
            )
            if not exists:
                s.add(
                    FeatureRow(
                        meter_id=d.meter_id,
                        window_start=ws,
                        feature_version=d.feature_version,
                        values=_clean(d.features),
                    )
                )
            pr = d.prediction
            s.add(
                PredictionRow(
                    decision_id=d.decision_id,
                    meter_id=d.meter_id,
                    window_start=ws,
                    model_version=d.model_version,
                    peak_probability=pr.peak_probability,
                    raw_score=pr.raw_score,
                    forecast_kw=pr.forecast_kw,
                    interval_low_kw=pr.interval_low_kw,
                    interval_high_kw=pr.interval_high_kw,
                    ensemble_std=pr.ensemble_std,
                    conformal_set=pr.conformal_set,
                )
            )
            s.add(
                DecisionRow(
                    decision_id=d.decision_id,
                    meter_id=d.meter_id,
                    window_start=ws,
                    timestamp=_ts(d.timestamp),
                    decision=d.decision,
                    action=d.recommended_action.value,
                    risk_score=d.risk_score,
                    risk_level=d.risk_level.value,
                    confidence=d.confidence,
                    anomaly_score=d.anomaly_score,
                    is_anomalous=d.is_anomalous,
                    expected_savings=d.expected_impact.get("expected_savings"),
                    model_version=d.model_version,
                    feature_version=d.feature_version,
                    policy_version=d.policy_version,
                    drift_status=d.drift_status,
                    dq_status=str(d.data_quality.get("status")),
                    record=rec,
                )
            )
            s.add(
                ExplanationRow(
                    decision_id=d.decision_id,
                    top_factors=rec["top_factors"],
                    counterfactuals=rec["counterfactuals"],
                    evidence=rec["historical_evidence"],
                    reasoning=rec["reasoning"],
                )
            )
            if d.is_anomalous:
                s.add(
                    AnomalyRow(
                        decision_id=d.decision_id,
                        meter_id=d.meter_id,
                        window_start=ws,
                        score=d.anomaly_score,
                        detectors=d.anomaly_flags,
                    )
                )
        self.audit(
            "decision-engine",
            "DECISION_MADE",
            "decision",
            d.decision_id,
            {
                "meter_id": d.meter_id,
                "window_start": str(ws),
                "action": d.recommended_action.value,
                "risk_score": d.risk_score,
                "model_version": d.model_version,
                "policy_version": d.policy_version,
                "feature_version": d.feature_version,
                "record_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest(),
            },
        )

    def resolve_outcome(self, decision_id: str, y_future_kw: float, y_peak: int) -> None:
        with self.session() as s:
            row = s.get(PredictionRow, decision_id)
            if row is not None and row.resolved_at is None:
                row.y_future_kw, row.y_peak, row.resolved_at = y_future_kw, y_peak, datetime.now(UTC)

    def save_model_version(self, version: str, classifier: str, status: str, meta: dict[str, Any]) -> None:
        with self.session() as s:
            s.merge(ModelVersionRow(version=version, classifier=classifier, status=status, meta=_clean(meta)))

    def save_metrics(self, model_version: str, scope: str, metrics: dict[str, Any]) -> None:
        with self.session() as s:
            s.add(ModelMetricRow(model_version=model_version, scope=scope, metrics=_clean(metrics)))

    def save_drift(self, model_version: str, report: dict[str, Any]) -> None:
        with self.session() as s:
            s.add(DriftMetricRow(model_version=model_version, overall=report["overall"], report=_clean(report)))

    def save_dq(self, scope: str, report: dict[str, Any]) -> None:
        with self.session() as s:
            s.add(DataQualityRow(scope=scope, status=str(report.get("status", "OK")), report=_clean(report)))

    def save_system_snapshot(self, snap: dict[str, Any]) -> None:
        with self.session() as s:
            s.add(SystemMetricRow(snapshot=_clean(snap)))

    def latest_system_snapshot(self) -> dict[str, Any] | None:
        with self.session() as s:
            row = s.scalars(select(SystemMetricRow).order_by(desc(SystemMetricRow.id)).limit(1)).first()
            return dict(row.snapshot) if row else None

    def audit(self, actor: str, action: str, entity: str, entity_id: str, details: dict[str, Any]) -> None:
        with self._audit_lock, self.session() as s:
            last = s.scalars(select(AuditLogRow.hash).order_by(desc(AuditLogRow.id)).limit(1)).first()
            prev = last or GENESIS
            ts = datetime.now(UTC)
            body = json.dumps(
                {
                    "ts": ts.isoformat(),
                    "actor": actor,
                    "action": action,
                    "entity": entity,
                    "entity_id": entity_id,
                    "details": _clean(details),
                    "prev": prev,
                },
                sort_keys=True,
            )
            s.add(
                AuditLogRow(
                    ts=ts,
                    actor=actor,
                    action=action,
                    entity=entity,
                    entity_id=entity_id,
                    details=_clean(details),
                    prev_hash=prev,
                    hash=hashlib.sha256(body.encode()).hexdigest(),
                )
            )

    # ---------------------------------------------------------------- reads
    def verify_audit_chain(self) -> dict[str, Any]:
        with self.session() as s:
            rows = list(s.scalars(select(AuditLogRow).order_by(AuditLogRow.id)))
        prev = GENESIS
        for r in rows:
            ts = r.ts if r.ts.tzinfo else r.ts.replace(tzinfo=UTC)
            body = json.dumps(
                {
                    "ts": ts.isoformat(),
                    "actor": r.actor,
                    "action": r.action,
                    "entity": r.entity,
                    "entity_id": r.entity_id,
                    "details": r.details,
                    "prev": prev,
                },
                sort_keys=True,
            )
            if r.prev_hash != prev or hashlib.sha256(body.encode()).hexdigest() != r.hash:
                return {"valid": False, "broken_at_id": r.id, "checked": len(rows)}
            prev = r.hash
        return {"valid": True, "checked": len(rows)}

    def get_decision(self, decision_id: str) -> dict[str, Any] | None:
        with self.session() as s:
            row = s.get(DecisionRow, decision_id)
            return dict(row.record) if row else None

    def audit_trail(self, decision_id: str) -> list[dict[str, Any]]:
        with self.session() as s:
            rows = s.scalars(select(AuditLogRow).where(AuditLogRow.entity_id == decision_id))
            return [
                {"ts": r.ts, "actor": r.actor, "action": r.action, "details": r.details, "hash": r.hash} for r in rows
            ]

    def latest_decision(self, meter_id: str | None = None) -> dict[str, Any] | None:
        with self.session() as s:
            q = select(DecisionRow).order_by(desc(DecisionRow.window_start), desc(DecisionRow.timestamp))
            if meter_id:
                q = q.where(DecisionRow.meter_id == meter_id)
            row = s.scalars(q.limit(1)).first()
            return dict(row.record) if row else None

    def latest_features(self, meter_id: str) -> dict[str, Any] | None:
        with self.session() as s:
            row = s.scalars(
                select(FeatureRow)
                .where(FeatureRow.meter_id == meter_id)
                .order_by(desc(FeatureRow.window_start))
                .limit(1)
            ).first()
            if row is None:
                return None
            return {"meter_id": row.meter_id, "window_start": row.window_start, **row.values}

    def frame(
        self, table: str, limit: int = 5000, order_col: str | None = None, where: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        allowed = {
            "events",
            "quarantine",
            "features",
            "predictions",
            "decisions",
            "explanations",
            "anomalies",
            "model_versions",
            "model_metrics",
            "drift_metrics",
            "data_quality_results",
            "audit_logs",
            "system_metrics",
        }
        if table not in allowed:
            raise ValueError(f"unknown table {table}")
        model = {
            m.__tablename__: m
            for m in (
                EventRow,
                QuarantineRow,
                FeatureRow,
                PredictionRow,
                DecisionRow,
                ExplanationRow,
                AnomalyRow,
                ModelVersionRow,
                ModelMetricRow,
                DriftMetricRow,
                DataQualityRow,
                AuditLogRow,
                SystemMetricRow,
            )
        }[table]
        q = select(model)
        for k, v in (where or {}).items():
            q = q.where(getattr(model, k) == v)
        if order_col:
            q = q.order_by(desc(getattr(model, order_col)))
        q = q.limit(limit)
        with self.engine.connect() as c:
            return pd.read_sql(q, c)

    def counts(self) -> dict[str, int]:
        out = {}
        with self.session() as s:
            for m in (EventRow, QuarantineRow, DecisionRow, PredictionRow, AnomalyRow, AuditLogRow):
                out[m.__tablename__] = int(s.scalar(select(func.count()).select_from(m)) or 0)
        return out


__all__ = ["IntegrityError", "Repository"]
