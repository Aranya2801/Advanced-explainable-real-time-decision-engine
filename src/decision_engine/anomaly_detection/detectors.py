"""Anomaly detection: heterogeneous detectors + calibrated percentile ensemble.

Detector coverage by anomaly type:

| detector          | point | contextual | collective | distribution shift |
|-------------------|:-----:|:----------:|:----------:|:------------------:|
| robust z (MAD)    |  ✓    |    ✓       |            |                    |
| Isolation Forest  |  ✓    |    ✓       |            |                    |
| LOF (novelty)     |  ✓    |    ✓       |            |                    |
| Autoencoder       |  ✓    |    ✓       |    ~       |                    |
| CUSUM (stateful)  |       |            |    ✓       |        ✓           |

Raw scores live on incomparable scales, so each is mapped to its **training ECDF
percentile**; the ensemble is the mean percentile, re-mapped through its own training
ECDF so the final score reads as "more anomalous than X% of training windows".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# Detectors see *relative* signals for regime-like quantities (voltage deviation from its own
# 24h level rather than absolute voltage): a slow covariate shift (e.g. a transformer tap
# change) is a drift-monitoring concern, not an anomaly — absolute voltage made every post-shift
# window look novel to Isolation Forest / LOF (see research/reports, anomaly experiment).
ANOMALY_FEATURES: list[str] = [
    "power_mean",
    "power_max",
    "power_std",
    "reactive_mean",
    "voltage_dev_24h",
    "intensity_mean",
    "sub1_wh",
    "sub2_wh",
    "sub3_wh",
    "unmetered_kw",
    "hour_sin",
    "hour_cos",
    "zscore_24h",
    "dev_from_yesterday",
]


class ECDF:
    def __init__(self, values: np.ndarray) -> None:
        v = np.asarray(values, float)
        self.sorted = np.sort(v[~np.isnan(v)])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        out = np.searchsorted(self.sorted, x, side="right") / max(len(self.sorted), 1)
        return np.where(np.isnan(x), 0.5, out)


def _residual(X: pd.DataFrame) -> np.ndarray:
    base = X["baseline_same_time_7d"].fillna(X["power_roll_mean_288"]).fillna(X["power_mean"])
    return (X["power_mean"] - base).to_numpy(dtype=float)


def _spike(X: pd.DataFrame) -> np.ndarray:
    """Intra-window spike magnitude: (max - mean) relative to the window's mean load."""
    return ((X["power_max"] - X["power_mean"]) / X["power_mean"].clip(lower=0.1)).to_numpy(dtype=float)


@dataclass
class CusumState:
    pos: float = 0.0
    neg: float = 0.0


@dataclass
class AnomalyEnsemble:
    cfg: dict[str, Any]
    seed: int = 42
    detectors: list[str] = field(default_factory=list)
    _prep: Pipeline | None = None
    _iforest: IsolationForest | None = None
    _lof: LocalOutlierFactor | None = None
    _ae: MLPRegressor | None = None
    _res_med: float = 0.0
    _res_mad: float = 1.0
    _spk_med: float = 0.0
    _spk_mad: float = 1.0
    _ecdf: dict[str, ECDF] = field(default_factory=dict)
    _ens_ecdf: ECDF | None = None
    cusum_states: dict[str, CusumState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.detectors = list(self.cfg.get("detectors", []))

    # ---------------------------------------------------------------- fitting
    def fit(self, X: pd.DataFrame) -> AnomalyEnsemble:
        rng = np.random.default_rng(self.seed)
        Xa = X[ANOMALY_FEATURES]
        self._prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Z = self._prep.fit_transform(Xa)
        r = _residual(X)
        r = r[~np.isnan(r)]
        self._res_med = float(np.median(r))
        self._res_mad = float(np.median(np.abs(r - self._res_med)) * 1.4826) or 1.0
        spk = _spike(X)
        spk = spk[~np.isnan(spk)]
        self._spk_med = float(np.median(spk))
        self._spk_mad = float(np.median(np.abs(spk - self._spk_med)) * 1.4826) or 1.0
        if "isolation_forest" in self.detectors:
            c = self.cfg.get("isolation_forest", {})
            self._iforest = IsolationForest(
                n_estimators=c.get("n_estimators", 200),
                contamination=c.get("contamination", "auto"),
                random_state=self.seed,
                n_jobs=-1,
            ).fit(Z)
        if "lof" in self.detectors:
            sub = Z[rng.choice(len(Z), size=min(len(Z), 8000), replace=False)]
            self._lof = LocalOutlierFactor(
                n_neighbors=self.cfg.get("lof", {}).get("n_neighbors", 35), novelty=True
            ).fit(sub)
        if "autoencoder" in self.detectors:
            c = self.cfg.get("autoencoder", {})
            self._ae = MLPRegressor(
                hidden_layer_sizes=tuple(c.get("hidden_layers", [16, 4, 16])),
                max_iter=c.get("max_iter", 300),
                early_stopping=True,
                random_state=self.seed,
            ).fit(Z, Z)
        raw = self._raw_scores(X, stateful=False, update_state=False)
        self._ecdf = {k: ECDF(v) for k, v in raw.items()}
        ens = self._ensemble_from_raw(raw)
        self._ens_ecdf = ECDF(ens)
        return self

    # ---------------------------------------------------------------- scoring
    def _cusum_batch(self, X: pd.DataFrame) -> np.ndarray:
        """Two-sided Page CUSUM on standardised residuals, run sequentially per meter."""
        k = self.cfg.get("cusum", {}).get("k", 0.5)
        z = (_residual(X) - self._res_med) / self._res_mad
        out = np.zeros(len(X))
        meters = X["meter_id"].to_numpy() if "meter_id" in X else np.zeros(len(X))
        for m in pd.unique(meters):
            idx = np.flatnonzero(meters == m)
            pos = neg = 0.0
            for i in idx:
                zi = 0.0 if np.isnan(z[i]) else float(np.clip(z[i], -10, 10))
                pos = max(0.0, pos + zi - k)
                neg = max(0.0, neg - zi - k)
                out[i] = max(pos, neg)
        return out

    def _cusum_online(self, X: pd.DataFrame, update_state: bool) -> np.ndarray:
        k = self.cfg.get("cusum", {}).get("k", 0.5)
        z = (_residual(X) - self._res_med) / self._res_mad
        out = np.zeros(len(X))
        for i, m in enumerate(X["meter_id"].astype(str).to_numpy()):
            st = self.cusum_states.get(m, CusumState())
            zi = 0.0 if np.isnan(z[i]) else float(np.clip(z[i], -10, 10))
            pos, neg = max(0.0, st.pos + zi - k), max(0.0, st.neg - zi - k)
            if update_state:
                self.cusum_states[m] = CusumState(pos, neg)
            out[i] = max(pos, neg)
        return out

    def _raw_scores(self, X: pd.DataFrame, stateful: bool, update_state: bool) -> dict[str, np.ndarray]:
        assert self._prep is not None
        Z = self._prep.transform(X[ANOMALY_FEATURES])
        s: dict[str, np.ndarray] = {}
        if "robust_zscore" in self.detectors:
            # max of contextual (residual vs. 7-day baseline) and point (intra-window spike) z
            z_ctx = np.abs((_residual(X) - self._res_med) / self._res_mad)
            z_spk = np.abs((_spike(X) - self._spk_med) / self._spk_mad)
            s["robust_zscore"] = np.fmax(z_ctx, z_spk)
        if self._iforest is not None:
            s["isolation_forest"] = -self._iforest.score_samples(Z)
        if self._lof is not None:
            s["lof"] = -self._lof.score_samples(Z)
        if self._ae is not None:
            s["autoencoder"] = np.mean((self._ae.predict(Z) - Z) ** 2, axis=1)
        if "cusum" in self.detectors:
            s["cusum"] = self._cusum_online(X, update_state) if stateful else self._cusum_batch(X)
        return s

    def _ensemble_from_raw(self, raw: dict[str, np.ndarray]) -> np.ndarray:
        pct = np.column_stack([self._ecdf[k](v) for k, v in raw.items()])
        if self.cfg.get("ensemble", "mean_percentile") == "max_percentile":
            return pct.max(axis=1)
        return pct.mean(axis=1)

    def score(self, X: pd.DataFrame, stateful: bool = False, update_state: bool = False) -> pd.DataFrame:
        """Per-detector percentiles + ``anomaly_score`` (ensemble percentile in [0, 1])."""
        assert self._ens_ecdf is not None
        raw = self._raw_scores(X, stateful, update_state)
        out = pd.DataFrame({f"{k}_pct": self._ecdf[k](v) for k, v in raw.items()}, index=X.index)
        out["anomaly_score"] = self._ens_ecdf(self._ensemble_from_raw(raw))
        return out

    def feature_block(self, X: pd.DataFrame, stateful: bool = False, update_state: bool = False) -> pd.DataFrame:
        """Columns used as model features in the 'anomaly' feature group."""
        s = self.score(X, stateful, update_state)
        return pd.DataFrame(
            {
                "anomaly_score": s["anomaly_score"],
                "anomaly_iforest_pct": s.get("isolation_forest_pct", 0.5),
                "anomaly_cusum_pct": s.get("cusum_pct", 0.5),
            },
            index=X.index,
        )
