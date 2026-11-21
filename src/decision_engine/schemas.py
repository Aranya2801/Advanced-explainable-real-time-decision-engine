"""Domain data contracts (Pydantic) shared by streaming, API and storage layers.

The *event contract* mirrors the UCI Individual Household Electric Power Consumption
schema so that a live smart-meter feed, the synthetic simulator and a replay of the
public dataset are interchangeable inputs.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVENT_SCHEMA_VERSION = "1.0"

MEASUREMENT_FIELDS: tuple[str, ...] = (
    "global_active_power",
    "global_reactive_power",
    "voltage",
    "global_intensity",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
)


class MeterEvent(BaseModel):
    """One smart-meter reading (1-minute resolution).

    Units follow the UCI dataset: power in kW (minute-averaged), voltage in V,
    intensity in A, sub-metering in Wh of active energy during the minute.
    Measurements are Optional because real meters drop fields; validation decides
    whether a record is usable or quarantined.
    """

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    schema_version: str = EVENT_SCHEMA_VERSION
    meter_id: str = Field(min_length=1, max_length=64)
    event_time: datetime
    ingest_time: datetime | None = None
    source: str = "simulator"
    global_active_power: float | None = None
    global_reactive_power: float | None = None
    voltage: float | None = None
    global_intensity: float | None = None
    sub_metering_1: float | None = None
    sub_metering_2: float | None = None
    sub_metering_3: float | None = None

    @field_validator("event_time", "ingest_time")
    @classmethod
    def _tz_aware(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return v
        return v.replace(tzinfo=UTC) if v.tzinfo is None else v.astimezone(UTC)

    def to_record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Action(StrEnum):
    NO_ACTION = "NO_ACTION"
    SHIFT_FLEXIBLE_LOAD = "SHIFT_FLEXIBLE_LOAD"
    REDUCE_LOAD_NOW = "REDUCE_LOAD_NOW"
    INVESTIGATE_ANOMALY = "INVESTIGATE_ANOMALY"
    HOLD_FOR_REVIEW = "HOLD_FOR_REVIEW"


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class FeatureContribution(BaseModel):
    feature: str
    value: float | None
    shap_value: float
    direction: str


class Counterfactual(BaseModel):
    lever: str
    description: str
    required_change_pct: float | None
    new_probability: float | None
    achievable: bool
    statement: str


class HistoricalEvidence(BaseModel):
    k: int
    peak_rate_among_similar: float
    mean_future_load_kw: float
    examples: list[dict[str, Any]]


class Prediction(BaseModel):
    model_version: str
    peak_probability: float
    raw_score: float
    forecast_kw: float
    interval_low_kw: float
    interval_high_kw: float
    interval_coverage_target: float
    conformal_set: list[int]
    ensemble_std: float
    peak_threshold_kw: float
    difficulty_sigma: float = float("nan")


class DecisionRecord(BaseModel):
    """The structured decision — the system's primary output."""

    decision_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    meter_id: str
    window_start: datetime
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    decision: str
    recommended_action: Action
    action_description: str
    risk_score: float
    risk_level: RiskLevel
    confidence: float
    prediction: Prediction
    anomaly_score: float
    anomaly_flags: dict[str, float]
    is_anomalous: bool
    expected_impact: dict[str, float]
    expected_costs: dict[str, float]
    reasoning: list[str]
    top_factors: list[FeatureContribution]
    counterfactuals: list[Counterfactual]
    historical_evidence: HistoricalEvidence | None
    data_quality: dict[str, Any]
    drift_status: str
    model_version: str
    feature_version: str
    policy_version: str
    features: dict[str, float | None]
    latency_ms: dict[str, float] = Field(default_factory=dict)
