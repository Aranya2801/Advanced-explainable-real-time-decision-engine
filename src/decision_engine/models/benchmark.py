"""Walk-forward model benchmarking framework."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.models.datasets import walk_forward_folds
from decision_engine.models.metrics import classification_metrics, regression_metrics
from decision_engine.models.zoo import TREE_SHAP_COMPATIBLE, make_classifier, make_regressor
from decision_engine.utils.logging import get_logger

log = get_logger(__name__)


def benchmark_classifiers(
    train: pd.DataFrame,
    features: list[str],
    names: list[str],
    model_cfg: dict[str, Any],
    n_folds: int,
    embargo: int,
    window_minutes: int,
    seed: int,
    peak_threshold: float,
) -> pd.DataFrame:
    rows = []
    for fold, (tr, va) in enumerate(walk_forward_folds(train, n_folds, embargo, window_minutes)):
        for name in names:
            try:
                model = make_classifier(name, model_cfg, seed, peak_threshold=peak_threshold)
            except ImportError as exc:  # pragma: no cover
                log.warning("skip_model", extra={"model": name, "reason": str(exc)})
                continue
            t0 = time.perf_counter()
            model.fit(tr[features], tr["y_peak"])
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = model.predict_proba(va[features])[:, 1]
            inf_ms = (time.perf_counter() - t0) * 1000 / max(len(va), 1)
            m = classification_metrics(va["y_peak"].to_numpy(), p)
            rows.append(
                {
                    "fold": fold,
                    "model": name,
                    "fit_s": fit_s,
                    "infer_ms_per_row": inf_ms,
                    "n_train": len(tr),
                    "n_val": len(va),
                    **m,
                }
            )
            log.info("benchmark_fold", extra={"model": name, "fold": fold, "pr_auc": m["pr_auc"]})
    return pd.DataFrame(rows)


def benchmark_regressors(
    train: pd.DataFrame,
    features: list[str],
    names: list[str],
    model_cfg: dict[str, Any],
    n_folds: int,
    embargo: int,
    window_minutes: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for fold, (tr, va) in enumerate(walk_forward_folds(train, n_folds, embargo, window_minutes)):
        naive = make_regressor("persistence", model_cfg, seed).fit(va[features]).predict(va[features])
        for name in names:
            model = make_regressor(name, model_cfg, seed)
            t0 = time.perf_counter()
            model.fit(tr[features], tr["y_future_kw"])
            fit_s = time.perf_counter() - t0
            yhat = model.predict(va[features])
            m = regression_metrics(va["y_future_kw"].to_numpy(), yhat, naive)
            rows.append({"fold": fold, "model": name, "fit_s": fit_s, **m})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    agg = results.groupby("model")[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def select_champion(
    summary: pd.DataFrame,
    metric: str,
    restrict_to_tree_shap: bool = True,
    equivalence_margin: float = 0.0,
    tie_break: str = "brier",
) -> str:
    """Evidence-based selection with practical equivalence.

    Models whose mean ``metric`` lies within ``equivalence_margin`` of the best are treated
    as statistically tied (fold-to-fold std is typically larger than such gaps); among tied
    models the lowest mean ``tie_break`` (a proper scoring rule, Brier by default) wins.
    """
    cand = summary
    if restrict_to_tree_shap:
        cand = summary[summary["model"].isin(TREE_SHAP_COMPATIBLE)]
    col = f"{metric}_mean"
    best = float(cand[col].max())
    tied = cand[cand[col] >= best - equivalence_margin]
    if len(tied) > 1 and f"{tie_break}_mean" in tied:
        return str(tied.sort_values(f"{tie_break}_mean").iloc[0]["model"])
    return str(cand.sort_values(col, ascending=False).iloc[0]["model"])


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean difference a-b across folds with a bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
