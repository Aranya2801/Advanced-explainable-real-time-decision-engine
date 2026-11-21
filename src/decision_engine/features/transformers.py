"""Feature engineering on the regular window grid.

A single pure function, ``compute_meter_features``, is used by **both** the offline
training pipeline and the online feature store (which calls it on a bounded ring buffer
and keeps the last row). One implementation => no training/serving skew by construction.

Leakage discipline: every feature at window *t* uses only windows ``<= t`` (lags,
rolling windows and EWMs are all causal). Targets are built separately in ``targets``
and use only windows ``> t``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 6, 12)
DAY = 288  # 5-min windows per day
WEEK = 7 * DAY


def _rolling_slope(s: pd.Series, n: int) -> pd.Series:
    """Causal OLS slope over the last ``n`` windows (kW per window), fully vectorised.

    slope = (Σ t·y − t̄·Σ y) / Σ (t − t̄)²  with t the absolute position, so the
    estimate is identical whether computed on the full history or on a ring buffer.
    """
    t = pd.Series(np.arange(len(s), dtype=float), index=s.index)
    sum_y = s.rolling(n, min_periods=n).sum()
    sum_ty = (s * t).rolling(n, min_periods=n).sum()
    t_bar = t - (n - 1) / 2.0
    denom = float(((np.arange(n) - (n - 1) / 2.0) ** 2).sum())
    return (sum_ty - t_bar * sum_y) / denom


def _switch_frequency(s: pd.Series, n: int) -> pd.Series:
    """Number of direction changes of load in the last ``n`` windows (appliance cycling)."""
    d = np.sign(s.diff())
    changes = (d * d.shift(1) < 0).astype(float).where(d.notna() & d.shift(1).notna())
    return changes.rolling(n, min_periods=n).sum()


def tariff_context(ts: pd.Series, peak_hours: list[int], tz: str = "UTC") -> pd.DataFrame:
    local = ts.dt.tz_convert(tz)
    h = local.dt.hour + local.dt.minute / 60.0
    dow = local.dt.dayofweek
    ps, pe = min(peak_hours), max(peak_hours) + 1
    in_peak = local.dt.hour.isin(peak_hours)
    to_peak = ((ps - h) % 24).where(~in_peak, 0.0)
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * h / 24),
            "hour_cos": np.cos(2 * np.pi * h / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "is_weekend": (dow >= 5).astype(float),
            "is_peak_tariff": in_peak.astype(float),
            "hours_to_peak": to_peak.astype(float),
            "_peak_end": pe,
        },
        index=ts.index,
    ).drop(columns="_peak_end")


def compute_meter_features(
    g: pd.DataFrame, window_minutes: int, peak_hours: list[int], tz: str = "UTC"
) -> pd.DataFrame:
    """Features for a single meter on a regular, time-sorted window grid."""
    g = g.sort_values("window_start")
    p = g["power_mean"].astype(float)
    f = pd.DataFrame(index=g.index)
    f["meter_id"] = g["meter_id"]
    f["window_start"] = g["window_start"]

    # current window aggregates
    for c in (
        "power_mean",
        "power_max",
        "power_std",
        "reactive_mean",
        "voltage_mean",
        "intensity_mean",
        "sub1_wh",
        "sub2_wh",
        "sub3_wh",
    ):
        f[c] = g[c].astype(float)
    to_kw = 60.0 / (1000.0 * window_minutes)
    sub_total_kw = (g["sub1_wh"] + g["sub2_wh"] + g["sub3_wh"]) * to_kw
    f["sub3_share"] = (g["sub3_wh"] * to_kw / p.where(p > 0)).clip(0, 1)
    f["unmetered_kw"] = (p - sub_total_kw).clip(lower=0)
    f["completeness"] = (g["event_count"] / window_minutes).clip(upper=1.0)

    # lags
    for k in LAGS:
        f[f"power_lag_{k}"] = p.shift(k)
    f["power_lag_288"] = p.shift(DAY)
    f["power_lag_2016"] = p.shift(WEEK)
    f["baseline_same_time_7d"] = pd.concat([p.shift(DAY * k) for k in range(1, 8)], axis=1).mean(axis=1, skipna=True)

    # rolling / smoothing (min_periods guards against early, unstable estimates)
    f["power_roll_mean_12"] = p.rolling(12, min_periods=6).mean()
    f["power_roll_std_12"] = p.rolling(12, min_periods=6).std()
    f["power_roll_mean_36"] = p.rolling(36, min_periods=18).mean()
    f["power_roll_mean_288"] = p.rolling(DAY, min_periods=DAY // 2).mean()
    f["power_roll_std_288"] = p.rolling(DAY, min_periods=DAY // 2).std()
    f["power_roll_max_288"] = p.rolling(DAY, min_periods=DAY // 2).max()
    f["power_roll_mean_2016"] = p.rolling(WEEK, min_periods=DAY).mean()
    f["power_ewm_12"] = p.ewm(span=12, adjust=False, ignore_na=True).mean()

    # dynamics
    f["power_diff_1"] = p.diff()
    f["power_pct_change_12"] = (p / f["power_roll_mean_12"].shift(1) - 1).replace([np.inf, -np.inf], np.nan)
    f["power_volatility_12"] = p.diff().rolling(12, min_periods=6).std()
    f["power_trend_slope_12"] = _rolling_slope(p.ffill(), 12)
    f["power_switch_freq_12"] = _switch_frequency(p, 12)

    # baselines & contextual deviation
    f["dev_from_yesterday"] = p - f["power_lag_288"]
    f["zscore_24h"] = (p - f["power_roll_mean_288"]) / f["power_roll_std_288"].where(f["power_roll_std_288"] > 1e-6)
    v = g["voltage_mean"].astype(float)
    f["voltage_dev_24h"] = v - v.rolling(DAY, min_periods=DAY // 2).mean()

    ctx = tariff_context(g["window_start"], peak_hours, tz)
    f = pd.concat([f, ctx], axis=1)
    f["load_x_peak"] = f["power_roll_mean_12"] * f["is_peak_tariff"]
    f["load_x_hours_to_peak"] = f["power_ewm_12"] / (1.0 + f["hours_to_peak"])
    return f


def compute_features(windows: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """Offline: features for all meters. ``cfg`` is an ``AppConfig``."""
    tariff = cfg.policy["tariff"]
    parts = [
        compute_meter_features(g, cfg.window_minutes, tariff["peak_hours"], tariff.get("timezone", "UTC"))
        for _, g in windows.groupby("meter_id", sort=True)
    ]
    return pd.concat(parts, ignore_index=True)


def make_targets(windows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Future mean load over windows (t, t+horizon] per meter — strictly future."""
    out = []
    for _, g in windows.groupby("meter_id", sort=True):
        g = g.sort_values("window_start")
        p = g["power_mean"].astype(float)
        fut = p.shift(-horizon).rolling(horizon, min_periods=max(horizon // 2, 1)).mean()
        out.append(pd.DataFrame({"meter_id": g["meter_id"], "window_start": g["window_start"], "y_future_kw": fut}))
    return pd.concat(out, ignore_index=True)
