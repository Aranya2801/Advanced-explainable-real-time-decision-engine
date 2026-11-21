"""Evaluation metrics (classification, probabilistic calibration, regression, intervals)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width-bin ECE: Σ_b |B_b|/n · |acc(B_b) − conf(B_b)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, list[Any]]:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf.append(float(p[m].mean()))
            acc.append(float(np.asarray(y)[m].mean()))
            cnt.append(int(m.sum()))
    return {"confidence": conf, "accuracy": acc, "count": cnt}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    pred = p >= threshold
    out = {
        "n": float(len(y)),
        "prevalence": float(y.mean()),
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": expected_calibration_error(y, p),
        "threshold": float(threshold),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = out["pr_auc"] = float("nan")
    return out


def regression_metrics(y: np.ndarray, yhat: np.ndarray, y_naive: np.ndarray | None = None) -> dict[str, float]:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = y - yhat
    out = {
        "mae": float(mean_absolute_error(y, yhat)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "smape": float(np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(yhat) + 1e-9))),
        "bias": float(err.mean()),
    }
    if y_naive is not None:
        mask = ~np.isnan(y_naive)
        naive_mae = float(np.mean(np.abs(y[mask] - y_naive[mask])))
        out["mase_vs_persistence"] = float(out["mae"] / naive_mae) if naive_mae > 0 else float("nan")
    return out


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> dict[str, float]:
    y = np.asarray(y, float)
    covered = (y >= lo) & (y <= hi)
    width = hi - lo
    # Winkler / interval score (lower is better)
    score = width + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return {
        "coverage": float(covered.mean()),
        "target_coverage": 1 - alpha,
        "mean_width": float(width.mean()),
        "interval_score": float(score.mean()),
    }
