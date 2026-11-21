"""Post-hoc probability calibration (fitted on the time-ordered calibration slice)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class ProbabilityCalibrator:
    method: str = "isotonic"  # isotonic | sigmoid | none
    model: Any = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> ProbabilityCalibrator:
        p_raw = np.asarray(p_raw, float)
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
            self.model.fit(p_raw, y)
        elif self.method == "sigmoid":  # Platt scaling on the logit
            self.model = LogisticRegression()
            self.model.fit(_logit(p_raw).reshape(-1, 1), y)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(p_raw, float)
        if self.method == "isotonic" and self.model is not None:
            return np.asarray(self.model.predict(p_raw))
        if self.method == "sigmoid" and self.model is not None:
            return np.asarray(self.model.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1])
        return p_raw


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def binary_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-9, 1 - 1e-9))
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
