"""Leakage-safe temporal dataset construction.

* Splits are by **time**, never random: ``train | embargo | calibration | embargo | test``.
* The embargo gap equals the forecast horizon, so no training target window overlaps
  a calibration / test feature window (targets look ``horizon`` windows ahead).
* The peak threshold (classification label definition) is estimated on **train only**.
* Walk-forward CV uses expanding training windows with the same embargo.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    peak_threshold_kw: float
    boundaries: dict[str, str]


def _cut(times: pd.Series, frac_from_end: float) -> pd.Timestamp:
    uniq = np.sort(times.unique())
    return pd.Timestamp(uniq[int(len(uniq) * (1 - frac_from_end))])


def temporal_split(
    df: pd.DataFrame,
    test_fraction: float,
    calibration_fraction: float,
    embargo_windows: int,
    window_minutes: int,
    peak_quantile: float,
    target_col: str = "y_future_kw",
) -> TemporalSplit:
    df = df.dropna(subset=[target_col]).sort_values(["window_start", "meter_id"])
    gap = pd.Timedelta(minutes=window_minutes * embargo_windows)
    test_start = _cut(df["window_start"], test_fraction)
    pre = df[df["window_start"] < test_start - gap]
    cal_start = _cut(pre["window_start"], calibration_fraction)
    train = pre[pre["window_start"] < cal_start - gap].copy()
    cal = pre[pre["window_start"] >= cal_start].copy()
    test = df[df["window_start"] >= test_start].copy()
    thr = float(train[target_col].quantile(peak_quantile))
    for part in (train, cal, test):
        part["y_peak"] = (part[target_col] > thr).astype(int)
    return TemporalSplit(
        train,
        cal,
        test,
        thr,
        {
            "train_start": str(train["window_start"].min()),
            "train_end": str(train["window_start"].max()),
            "calibration_start": str(cal["window_start"].min()),
            "calibration_end": str(cal["window_start"].max()),
            "test_start": str(test["window_start"].min()),
            "test_end": str(test["window_start"].max()),
            "embargo": str(gap),
        },
    )


def walk_forward_folds(
    df: pd.DataFrame, n_folds: int, embargo_windows: int, window_minutes: int, min_train_frac: float = 0.4
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window walk-forward folds over ``df`` (already time-sorted training data)."""
    times = np.sort(df["window_start"].unique())
    gap = pd.Timedelta(minutes=window_minutes * embargo_windows)
    start = int(len(times) * min_train_frac)
    step = (len(times) - start) // n_folds
    for k in range(n_folds):
        val_lo = pd.Timestamp(times[start + k * step])
        val_hi = pd.Timestamp(times[min(start + (k + 1) * step, len(times) - 1)])
        tr = df[df["window_start"] < val_lo - gap]
        va = df[(df["window_start"] >= val_lo) & (df["window_start"] < val_hi)]
        if len(tr) and len(va):
            yield tr, va
