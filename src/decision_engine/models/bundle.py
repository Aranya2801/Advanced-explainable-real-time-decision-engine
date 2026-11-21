"""The deployable model bundle: everything needed to reproduce a prediction.

A bundle is immutable once written; its ``version`` is recorded on every decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from decision_engine.anomaly_detection.detectors import AnomalyEnsemble
from decision_engine.explainability.evidence import HistoricalEvidenceIndex
from decision_engine.explainability.shap_explainer import TreeShapExplainer
from decision_engine.uncertainty.calibration import ProbabilityCalibrator
from decision_engine.uncertainty.conformal import ConformalClassifier, SplitConformalRegressor


@dataclass
class ModelBundle:
    version: str
    created_at: str
    classifier_name: str
    feature_names: list[str]
    feature_version: str
    dataset_fingerprint: str
    config_fingerprint: str
    peak_threshold_kw: float
    decision_threshold: float
    classifier: Any
    members: list[Any]
    calibrator: ProbabilityCalibrator
    regressor: Any
    conformal_reg: SplitConformalRegressor
    calibration_scores: np.ndarray
    conformal_cls: ConformalClassifier
    anomaly: AnomalyEnsemble
    evidence: HistoricalEvidenceIndex
    drift_reference: pd.DataFrame
    feature_bounds: dict[str, tuple[float, float]]
    global_importance: pd.DataFrame
    metrics: dict[str, Any] = field(default_factory=dict)
    sigma_median: float = 0.1
    sigma_model: Any = None
    calibration_method: str = "isotonic"
    drift_thresholds: dict[str, tuple[float, float]] = field(default_factory=dict)
    ph_lambda: float | None = None
    _explainer: TreeShapExplainer | None = field(default=None, repr=False)

    # ---------------------------------------------------------------- inference
    def sigma(self, X: pd.DataFrame) -> np.ndarray:
        """Local difficulty σ̂(x) for normalised conformal intervals.

        A LightGBM model of |cross-fitted residual| (locally-weighted conformal, Lei et al.
        2018); falls back to recent volatility if no model was trained.
        """
        if self.sigma_model is not None:
            return np.clip(self.sigma_model.predict(X[self.feature_names]), 0.05, None)
        return X["power_roll_std_12"].fillna(self.sigma_median).to_numpy(dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.classifier.predict_proba(X[self.feature_names])[:, 1]
        return self.calibrator.transform(raw)

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        Xf = X[self.feature_names]
        p_raw = self.classifier.predict_proba(Xf)[:, 1]
        p_cal = self.calibrator.transform(p_raw)
        if self.members:
            mp = np.column_stack([self.calibrator.transform(m.predict_proba(Xf)[:, 1]) for m in self.members])
            ens_std = mp.std(axis=1)
        else:
            ens_std = np.zeros(len(X))
        yhat = np.clip(self.regressor.predict(Xf), 0, None)
        sig = self.sigma(X)
        lo, hi = self.conformal_reg.interval(yhat, sig)
        return {"p_raw": p_raw, "p": p_cal, "ensemble_std": ens_std, "forecast": yhat, "lo": lo, "hi": hi, "sigma": sig}

    @property
    def explainer(self) -> TreeShapExplainer:
        if self._explainer is None:
            self._explainer = TreeShapExplainer(self.classifier, self.feature_names)
        return self._explainer

    # ---------------------------------------------------------------- persistence
    def save(self, root: Path) -> Path:
        d = root / self.version
        d.mkdir(parents=True, exist_ok=True)
        self._explainer = None
        joblib.dump(self, d / "bundle.joblib", compress=3)
        meta = {
            "version": self.version,
            "created_at": self.created_at,
            "classifier": self.classifier_name,
            "feature_names": self.feature_names,
            "feature_version": self.feature_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "config_fingerprint": self.config_fingerprint,
            "peak_threshold_kw": self.peak_threshold_kw,
            "decision_threshold": self.decision_threshold,
            "conformal_q_hat": self.conformal_reg.q_hat,
            "calibration_method": self.calibration_method,
            "metrics": self.metrics,
        }
        (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        self.global_importance.to_csv(d / "global_importance.csv", index=False)
        return d

    def serving_mode(self, n_jobs: int = 1) -> ModelBundle:
        """Single-row inference is dominated by thread-pool start-up when estimators use all
        cores; serving uses one thread per estimator (predictions are unchanged)."""
        from sklearn.pipeline import Pipeline

        def _set(est: Any) -> None:
            target = est.steps[-1][1] if isinstance(est, Pipeline) else est
            if hasattr(target, "n_jobs"):
                try:
                    target.set_params(n_jobs=n_jobs)
                except ValueError:
                    target.n_jobs = n_jobs

        for est in [self.classifier, *self.members, self.regressor, self.sigma_model]:
            if est is not None:
                _set(est)
        if self.anomaly._iforest is not None:
            self.anomaly._iforest.set_params(n_jobs=n_jobs)
        return self

    @staticmethod
    def load(path: Path) -> ModelBundle:
        obj = joblib.load(path / "bundle.joblib" if path.is_dir() else path)  # nosec B301 - own artifact
        if not isinstance(obj, ModelBundle):
            raise TypeError("Not a ModelBundle")
        return obj.serving_mode()
