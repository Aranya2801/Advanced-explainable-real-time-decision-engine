"""Exact TreeSHAP explanations tied to the deployed model's actual output.

Explanations are computed on the **uncalibrated** booster's raw margin (log-odds for
LightGBM / XGBoost, probability for Random Forest). Additivity is exact:

    base_value + Σ_j φ_j(x) == f_raw(x)

and is asserted at runtime (``check_additivity``) and in tests. The calibrated
probability is a monotone (isotonic) transform of f_raw, so the *sign* and *ranking*
of contributions carry over; magnitudes are reported in the raw output space and the
output space is stated in every explanation payload.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", message=".*TreeExplainer shap values output has changed.*")


@dataclass
class LocalExplanation:
    base_value: float
    raw_output: float
    shap_values: dict[str, float]
    output_space: str
    additivity_error: float

    def top(self, k: int = 5) -> list[tuple[str, float]]:
        return sorted(self.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]


class TreeShapExplainer:
    def __init__(self, model: Any, feature_names: list[str], background: pd.DataFrame | None = None) -> None:
        self.feature_names = feature_names
        self.prep: Pipeline | None = None
        est = model
        if isinstance(model, Pipeline):
            self.prep = Pipeline(model.steps[:-1])
            est = model.steps[-1][1]
        self.estimator = est
        name = type(est).__name__.lower()
        self.output_space = "probability" if "forest" in name else "log_odds"
        # Native TreeSHAP for boosters (exact, version-robust); shap.TreeExplainer otherwise.
        self.native = "xgb" if "xgb" in name else ("lgb" if "lgbm" in name else None)
        self.explainer = None if self.native else shap.TreeExplainer(est)
        if self.explainer is not None:
            ev = np.asarray(self.explainer.expected_value).ravel()
            self.base_value = float(ev[-1])
        else:
            self.base_value = float("nan")  # per-row bias column; constant for trees -> set lazily

    def _transform(self, X: pd.DataFrame) -> Any:
        Xf = X[self.feature_names]
        if self.prep is not None:
            return pd.DataFrame(self.prep.transform(Xf), columns=self.feature_names, index=X.index)
        return Xf

    def raw_output(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self._transform(X)
        if self.output_space == "probability":
            return np.asarray(self.estimator.predict_proba(Xt)[:, 1])
        if hasattr(self.estimator, "booster_"):  # lightgbm
            return np.asarray(self.estimator.predict(Xt, raw_score=True))
        import xgboost as xgb

        return np.asarray(self.estimator.get_booster().predict(xgb.DMatrix(Xt, missing=np.nan), output_margin=True))

    def _native_contrib(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self._transform(X)
        if self.native == "xgb":
            import xgboost as xgb

            dm = xgb.DMatrix(Xt, missing=np.nan)
            contrib = np.asarray(self.estimator.get_booster().predict(dm, pred_contribs=True))
        else:
            contrib = np.asarray(self.estimator.predict(Xt, pred_contrib=True))
        self.base_value = float(contrib[0, -1])
        return contrib[:, :-1]

    def shap_matrix(self, X: pd.DataFrame) -> np.ndarray:
        if self.native is not None:
            return self._native_contrib(X)
        assert self.explainer is not None
        sv = self.explainer.shap_values(self._transform(X))
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        return sv

    def explain_row(self, x: pd.DataFrame) -> LocalExplanation:
        sv = self.shap_matrix(x)[0]  # also refreshes base_value for native boosters
        raw = float(self.raw_output(x)[0])
        err = abs(self.base_value + float(sv.sum()) - raw)
        return LocalExplanation(
            base_value=self.base_value,
            raw_output=raw,
            shap_values={f: float(v) for f, v in zip(self.feature_names, sv, strict=True)},
            output_space=self.output_space,
            additivity_error=err,
        )

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        sv = self.shap_matrix(X)
        imp = pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean_abs_shap": np.abs(sv).mean(axis=0),
                "mean_shap": sv.mean(axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False)
        return imp.reset_index(drop=True)


def check_additivity(expl: LocalExplanation, tol: float = 1e-3) -> bool:
    return expl.additivity_error <= tol
