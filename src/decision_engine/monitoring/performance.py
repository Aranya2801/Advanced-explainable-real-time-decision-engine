"""Online model-performance monitoring with delayed ground truth.

Predictions are *pending* until their horizon elapses; the label (mean load over the
next ``horizon`` windows) is then computed from the observed stream and joined back.
Metrics are tracked by model version, time period and segment (meter, tariff period).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.models.metrics import classification_metrics, regression_metrics


@dataclass
class ResolvedPrediction:
    decision_id: str
    meter_id: str
    window_start: pd.Timestamp
    model_version: str
    p: float
    forecast: float
    lo: float
    hi: float
    sigma: float
    y_future_kw: float
    y_peak: int
    is_peak_tariff: bool


@dataclass
class PerformanceTracker:
    peak_threshold_kw: float
    maxlen: int = 20_000
    resolved: deque[ResolvedPrediction] = field(default_factory=lambda: deque(maxlen=20_000))

    def add(self, r: ResolvedPrediction) -> None:
        self.resolved.append(r)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.resolved])

    def metrics(self, last_n: int | None = None) -> dict[str, Any]:
        df = self.frame()
        if last_n:
            df = df.tail(last_n)
        if len(df) < 20:
            return {"n": len(df), "status": "insufficient_labels"}
        out: dict[str, Any] = {"n": len(df)}
        out["classification"] = classification_metrics(df["y_peak"].to_numpy(), df["p"].to_numpy())
        out["regression"] = regression_metrics(df["y_future_kw"].to_numpy(), df["forecast"].to_numpy())
        covered = (df["y_future_kw"] >= df["lo"]) & (df["y_future_kw"] <= df["hi"])
        out["interval_coverage"] = float(covered.mean())
        seg: dict[str, Any] = {}
        for key, g in df.groupby(["model_version", "meter_id", "is_peak_tariff"]):
            if len(g) >= 20:
                cm = classification_metrics(g["y_peak"].to_numpy(), g["p"].to_numpy())
                seg["|".join(map(str, key))] = {
                    "n": len(g),
                    "brier": cm["brier"],
                    "f1": cm["f1"],
                    "mae": float(np.mean(np.abs(g["y_future_kw"] - g["forecast"]))),
                }
        out["segments"] = seg
        return out
