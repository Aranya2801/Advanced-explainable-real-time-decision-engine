"""Relational schema (PostgreSQL in production, SQLite for local/tests).

Design notes
* Wide, queryable columns for what dashboards filter on (meter, time, action, risk);
  the full decision record is kept as JSON for exact reproducibility.
* Composite indexes follow the dominant access paths: "latest N for meter",
  "time range", "by action / risk level", "by model version".
* ``audit_logs`` is append-only and **hash-chained** (each row stores the SHA-256 of
  its content + the previous hash), making after-the-fact tampering detectable.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSON, list[Any]: JSON}


class EventRow(Base):
    __tablename__ = "events"
    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    meter_id: Mapped[str] = mapped_column(String(64))
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingest_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16))  # valid | warning | duplicate | late
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_events_meter_time", "meter_id", "event_time"),)


class QuarantineRow(Base):
    __tablename__ = "quarantine"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meter_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    reasons: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_quarantine_received", "received_at"),)


class FeatureRow(Base):
    __tablename__ = "features"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meter_id: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    feature_version: Mapped[str] = mapped_column(String(64))
    values: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (
        UniqueConstraint("meter_id", "window_start", "feature_version", name="uq_feature_window"),
        Index("ix_features_meter_window", "meter_id", "window_start"),
    )


class PredictionRow(Base):
    __tablename__ = "predictions"
    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    meter_id: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[str] = mapped_column(String(64))
    peak_probability: Mapped[float] = mapped_column(Float)
    raw_score: Mapped[float] = mapped_column(Float)
    forecast_kw: Mapped[float] = mapped_column(Float)
    interval_low_kw: Mapped[float] = mapped_column(Float)
    interval_high_kw: Mapped[float] = mapped_column(Float)
    ensemble_std: Mapped[float] = mapped_column(Float)
    conformal_set: Mapped[list[Any]] = mapped_column(JSON)
    y_future_kw: Mapped[float | None] = mapped_column(Float, nullable=True)  # delayed ground truth
    y_peak: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        Index("ix_pred_meter_window", "meter_id", "window_start"),
        Index("ix_pred_model_version", "model_version"),
    )


class DecisionRow(Base):
    __tablename__ = "decisions"
    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    meter_id: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    decision: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32))
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    anomaly_score: Mapped[float] = mapped_column(Float)
    is_anomalous: Mapped[bool] = mapped_column(Boolean)
    expected_savings: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(64))
    feature_version: Mapped[str] = mapped_column(String(64))
    policy_version: Mapped[str] = mapped_column(String(64))
    drift_status: Mapped[str] = mapped_column(String(16))
    dq_status: Mapped[str] = mapped_column(String(16))
    record: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (
        Index("ix_dec_meter_window", "meter_id", "window_start"),
        Index("ix_dec_timestamp", "timestamp"),
        Index("ix_dec_action_risk", "action", "risk_level"),
    )


class ExplanationRow(Base):
    __tablename__ = "explanations"
    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    top_factors: Mapped[list[Any]] = mapped_column(JSON)
    counterfactuals: Mapped[list[Any]] = mapped_column(JSON)
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    reasoning: Mapped[list[Any]] = mapped_column(JSON)


class AnomalyRow(Base):
    __tablename__ = "anomalies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(String(64))
    meter_id: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    score: Mapped[float] = mapped_column(Float)
    detectors: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_anom_meter_window", "meter_id", "window_start"),)


class ModelVersionRow(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    classifier: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    meta: Mapped[dict[str, Any]] = mapped_column(JSON)


class ModelMetricRow(Base):
    __tablename__ = "model_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    model_version: Mapped[str] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(32))
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_mm_version_time", "model_version", "computed_at"),)


class DriftMetricRow(Base):
    __tablename__ = "drift_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    model_version: Mapped[str] = mapped_column(String(64))
    overall: Mapped[str] = mapped_column(String(16))
    report: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_drift_time", "computed_at"),)


class DataQualityRow(Base):
    __tablename__ = "data_quality_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    scope: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    report: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_dq_time", "computed_at"),)


class AuditLogRow(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    entity: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(64))
    details: Mapped[dict[str, Any]] = mapped_column(JSON)
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64))
    __table_args__ = (Index("ix_audit_entity", "entity", "entity_id"),)


class SystemMetricRow(Base):
    """Periodic stream-processor snapshots (throughput, latency, DQ, drift) for dashboards."""

    __tablename__ = "system_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSON)
    __table_args__ = (Index("ix_sysmetrics_time", "computed_at"),)
