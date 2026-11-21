"""Data drift (PSI / KS / Jensen-Shannon / categorical) and concept drift (Page-Hinkley)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon


def _bins(ref: np.ndarray, n: int = 10) -> np.ndarray:
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, n + 1)))
    if len(qs) < 3:
        qs = np.linspace(ref.min() - 1e-9, ref.max() + 1e-9, n + 1)
    qs[0], qs[-1] = -np.inf, np.inf
    return qs


def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with reference-quantile bins.

    Rule of thumb: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 significant shift.
    """
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return float("nan")
    b = _bins(ref, n_bins)
    r = np.histogram(ref, b)[0] / len(ref) + eps
    c = np.histogram(cur, b)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def js_divergence(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return float("nan")
    b = _bins(ref, n_bins)
    r = np.histogram(ref, b)[0] + 1e-9
    c = np.histogram(cur, b)[0] + 1e-9
    return float(jensenshannon(r / r.sum(), c / c.sum(), base=2) ** 2)


def categorical_psi(ref: pd.Series, cur: pd.Series, eps: float = 1e-4) -> float:
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + eps
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + eps
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class DriftMonitor:
    reference: pd.DataFrame
    features: list[str]
    psi_warn: float = 0.1
    psi_alert: float = 0.25
    ks_pvalue_alert: float = 0.001
    js_alert: float = 0.1
    categorical: list[str] = field(default_factory=lambda: ["meter_id"])
    importance: dict[str, float] = field(default_factory=dict)  # feature -> share of mean |SHAP|
    impact_alert: float = 0.10
    # per-feature PSI thresholds calibrated on in-distribution blocks: feature -> (warn, alert)
    thresholds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def calibrate_null(
        self,
        in_dist: pd.DataFrame,
        block_rows: int,
        n_blocks: int = 80,
        q_warn: float = 0.95,
        q_alert: float = 0.99,
        seed: int = 0,
    ) -> dict[str, tuple[float, float]]:
        """Null-calibrated thresholds.

        Time-series features are autocorrelated, so any *short* live window looks shifted
        against a pooled reference (e.g. a weekly mean barely moves within one day). We
        therefore estimate each feature's PSI distribution over random **contiguous**
        in-distribution blocks of the live-window size and alert only beyond its 99th
        percentile (floored at the textbook 0.1 / 0.25).
        """
        rng = np.random.default_rng(seed)
        df = in_dist.sort_values("window_start") if "window_start" in in_dist else in_dist
        n = len(df)
        if n <= block_rows * 2:
            return {}
        null: dict[str, list[float]] = {f: [] for f in self.features}
        for _ in range(n_blocks):
            st = int(rng.integers(0, n - block_rows))
            blk = df.iloc[st : st + block_rows]
            for f in self.features:
                null[f].append(psi(self.reference[f].to_numpy(dtype=float), blk[f].to_numpy(dtype=float)))
        self.thresholds = {
            f: (
                max(self.psi_warn, float(np.nanquantile(v, q_warn))),
                max(self.psi_alert, float(np.nanquantile(v, q_alert))),
            )
            for f, v in null.items()
            if np.isfinite(v).any()
        }
        return self.thresholds

    def compute(self, current: pd.DataFrame) -> dict[str, Any]:
        rows = []
        for f in self.features:
            r = self.reference[f].to_numpy(dtype=float)
            c = current[f].to_numpy(dtype=float)
            rr, cc = r[~np.isnan(r)], c[~np.isnan(c)]
            if len(cc) < 10:
                continue
            ks = stats.ks_2samp(rr, cc)
            p_val = psi(r, c)
            js = js_divergence(r, c)
            status = "OK"
            if f in self.thresholds:
                warn_t, alert_t = self.thresholds[f]
                status = "ALERT" if p_val > alert_t else ("WARN" if p_val > warn_t else "OK")
            elif p_val > self.psi_alert or (js > self.js_alert and ks.pvalue < self.ks_pvalue_alert):
                status = "ALERT"
            elif p_val > self.psi_warn:
                status = "WARN"
            rows.append(
                {
                    "feature": f,
                    "psi": p_val,
                    "ks_stat": float(ks.statistic),
                    "ks_pvalue": float(ks.pvalue),
                    "js_divergence": js,
                    "ref_mean": float(np.mean(rr)),
                    "cur_mean": float(np.mean(cc)),
                    "ref_std": float(np.std(rr)),
                    "cur_std": float(np.std(cc)),
                    "status": status,
                }
            )
        cat = {
            c: categorical_psi(self.reference[c], current[c])
            for c in self.categorical
            if c in current and c in self.reference
        }
        df = pd.DataFrame(rows)
        n_alert = int((df["status"] == "ALERT").sum()) if len(df) else 0
        n_warn = int((df["status"] == "WARN").sum()) if len(df) else 0
        # Importance-weighted drift impact: share of the model's attribution mass that sits on
        # drifting features. A large shift in a feature the model ignores is reported but does
        # not, by itself, invalidate the model's decisions.
        if self.importance and len(df):
            alerted = df.loc[df["status"] == "ALERT", "feature"]
            warned = df.loc[df["status"] == "WARN", "feature"]
            impact = float(
                sum(self.importance.get(f, 0.0) for f in alerted)
                + 0.5 * sum(self.importance.get(f, 0.0) for f in warned)
            )
            overall = "ALERT" if impact >= self.impact_alert else ("WARN" if n_alert or n_warn else "OK")
        else:
            impact = float("nan")
            overall = "ALERT" if n_alert >= 2 else ("WARN" if n_alert or n_warn >= 3 else "OK")
        return {
            "overall": overall,
            "n_alert": n_alert,
            "n_warn": n_warn,
            "drift_impact": impact,
            "features": rows,
            "categorical_psi": cat,
            "n_current": len(current),
        }


def calibration_residual(p: float, y: int) -> float:
    """(p − y)² − p(1 − p): zero-mean under a calibrated, in-distribution model.

    E[(p−Y)²] = p(1−p) when Y ~ Bernoulli(p), so this stream needs no reference period —
    a sustained positive mean means outcomes are no longer consistent with the model.
    """
    return (p - y) ** 2 - p * (1 - p)


def calibrate_page_hinkley(
    p: np.ndarray,
    delta: float,
    stream_len: int,
    n_sims: int = 200,
    quantile: float = 0.99,
    seed: int = 0,
    known_mean: float | None = 0.0,
) -> float:
    """Monte-Carlo λ: the ``quantile`` of max PH statistic under the calibrated-model null.

    Outcomes are simulated as Y ~ Bernoulli(p) from the model's own probabilities, so the
    resulting λ gives ≈(1 − quantile) false-alarm probability per ``stream_len`` windows.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    maxima = []
    for _ in range(n_sims):
        ps = rng.choice(p, size=stream_len, replace=True)
        ys = (rng.random(stream_len) < ps).astype(float)
        x = (ps - ys) ** 2 - ps * (1 - ps)
        ref = np.cumsum(x) / np.arange(1, stream_len + 1) if known_mean is None else known_mean
        cum = np.cumsum(x - ref - delta)
        maxima.append(float(np.max(cum - np.minimum.accumulate(np.minimum(cum, 0.0)))))
    return float(np.quantile(maxima, quantile))


@dataclass
class PageHinkley:
    """Page-Hinkley test for an upward shift in the mean of a monitored loss stream."""

    delta: float = 0.005
    lam: float = 3.0
    min_samples: int = 30
    known_mean: float | None = None  # if the null mean is known (e.g. 0 for calibration residuals)
    n: int = 0
    mean: float = 0.0
    cum: float = 0.0
    min_cum: float = 0.0
    alarms: int = 0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        ref = self.mean if self.known_mean is None else self.known_mean
        self.cum += x - ref - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        if self.n >= self.min_samples and self.cum - self.min_cum > self.lam:
            self.alarms += 1
            self.n, self.mean, self.cum, self.min_cum = 0, 0.0, 0.0, 0.0
            return True
        return False

    @property
    def statistic(self) -> float:
        return float(self.cum - self.min_cum)


DETERMINISTIC_SOURCES = {"calendar", "decision_policy.tariff"}


def build_drift_monitor(cfg: Any, bundle: Any, registry: Any) -> DriftMonitor:
    """Monitor stochastic model inputs only; calendar features shift by construction."""
    mon = cfg.core["monitoring"]
    feats = [
        f
        for f in bundle.feature_names
        if f in bundle.drift_reference.columns
        and registry.definitions.get(f) is not None
        and registry.definitions[f].source not in DETERMINISTIC_SOURCES
    ]
    gi = bundle.global_importance
    total = float(gi["mean_abs_shap"].sum()) or 1.0
    importance = {r.feature: float(r.mean_abs_shap) / total for r in gi.itertuples()}
    m = DriftMonitor(
        bundle.drift_reference,
        feats,
        mon["psi_warn"],
        mon["psi_alert"],
        mon["ks_pvalue_alert"],
        mon["js_alert"],
        importance=importance,
        impact_alert=float(mon.get("drift_impact_alert", 0.10)),
    )
    m.thresholds = dict(getattr(bundle, "drift_thresholds", {}) or {})
    return m
