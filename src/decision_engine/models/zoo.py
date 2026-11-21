"""Model zoo: baselines -> classical ML -> gradient boosting -> neural.

Every estimator is wrapped so that it accepts a raw feature frame with NaNs:
tree boosters handle NaN natively; linear / neural / RF models get median imputation
(+ standardisation where scale matters) inside the pipeline, fitted on train folds only.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - optional
    xgb = None  # type: ignore[assignment]

TREE_SHAP_COMPATIBLE = {"lightgbm", "xgboost", "random_forest"}


class ColumnRule(BaseEstimator, RegressorMixin):
    """Naive forecaster: predicts the value of a single feature column."""

    def __init__(self, column: str = "power_roll_mean_12", fallback: str = "power_mean") -> None:
        self.column = column
        self.fallback = fallback

    def fit(self, X: pd.DataFrame, y: Any = None) -> ColumnRule:
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.column].to_numpy(dtype=float)
        fb = X[self.fallback].to_numpy(dtype=float)
        v = np.where(np.isnan(v), fb, v)
        return np.where(np.isnan(v), np.nanmedian(fb), v)


class PersistenceRuleClassifier(BaseEstimator, ClassifierMixin):
    """Baseline: P(peak) from a logistic map of (last-hour mean − threshold)."""

    def __init__(self, threshold: float = 2.0, scale: float = 0.25) -> None:
        self.threshold = threshold
        self.scale = scale

    def fit(self, X: pd.DataFrame, y: Any = None) -> PersistenceRuleClassifier:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        level = ColumnRule().predict(X)
        p = 1 / (1 + np.exp(-(level - self.threshold) / self.scale))
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def lgb_params(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    p = dict(cfg)
    p.update({"random_state": seed, "n_jobs": -1})
    return p


def make_classifier(
    name: str, model_cfg: dict[str, Any], seed: int, pos_weight: float = 1.0, peak_threshold: float = 2.0
) -> Any:
    if name == "persistence_rule":
        return PersistenceRuleClassifier(threshold=peak_threshold)
    if name == "logistic_regression":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        )
    if name == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=150,
                max_depth=14,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=seed,
                class_weight="balanced_subsample",
            ),
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    if name == "lightgbm":
        return lgb.LGBMClassifier(**lgb_params(model_cfg["lightgbm"], seed))
    if name == "xgboost":
        if xgb is None:
            raise ImportError("xgboost not installed")
        return xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
        )
    if name == "mlp":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=200, early_stopping=True, random_state=seed
            ),
        )
    raise ValueError(f"Unknown classifier: {name}")


def make_regressor(name: str, model_cfg: dict[str, Any], seed: int) -> Any:
    if name == "persistence":
        return ColumnRule("power_roll_mean_12")
    if name == "seasonal_naive":
        return ColumnRule("baseline_same_time_7d", fallback="power_roll_mean_12")
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=seed),
        )
    if name == "lightgbm":
        return lgb.LGBMRegressor(**lgb_params(model_cfg["lightgbm"], seed))
    raise ValueError(f"Unknown regressor: {name}")


def final_estimator(model: Any) -> Any:
    return model.steps[-1][1] if isinstance(model, Pipeline) else model
