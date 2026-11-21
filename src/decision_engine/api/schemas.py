"""API request/response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from decision_engine.schemas import MeterEvent


class DecisionRequest(BaseModel):
    meter_id: str = Field(min_length=1, max_length=64, examples=["meter-001"])
    features: dict[str, float | None] | None = Field(
        default=None, description="Explicit feature vector. If omitted, the latest online features are used."
    )
    window_start: str | None = None
    persist: bool = Field(default=False, description="Store the decision + audit record")
    explain: bool = True


class PredictionResponse(BaseModel):
    meter_id: str
    model_version: str
    peak_probability: float
    forecast_kw: float
    interval_low_kw: float
    interval_high_kw: float
    conformal_set: list[int]
    ensemble_std: float
    anomaly_score: float
    feature_version: str


class ExplainResponse(BaseModel):
    meter_id: str
    model_version: str
    output_space: str
    base_value: float
    raw_output: float
    additivity_error: float
    local_shap: dict[str, float]
    top_factors: list[dict[str, Any]]
    counterfactuals: list[dict[str, Any]]
    historical_evidence: dict[str, Any] | None
    global_importance: list[dict[str, Any]]


class EventBatch(BaseModel):
    events: list[MeterEvent] = Field(max_length=5000)


class IngestResponse(BaseModel):
    accepted: int
    quarantined: int
    published_to: str
    decisions: int = 0


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    components: dict[str, Any]
