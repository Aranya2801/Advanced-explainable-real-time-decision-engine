import numpy as np
import pandas as pd

from decision_engine.models.benchmark import paired_bootstrap_ci, select_champion
from decision_engine.models.datasets import temporal_split, walk_forward_folds
from decision_engine.models.metrics import classification_metrics, interval_metrics, regression_metrics


def test_select_champion_equivalence_tie_break():
    s = pd.DataFrame(
        {
            "model": ["random_forest", "xgboost", "lightgbm", "logistic_regression"],
            "pr_auc_mean": [0.790, 0.785, 0.70, 0.95],
            "brier_mean": [0.074, 0.064, 0.06, 0.01],
        }
    )
    assert select_champion(s, "pr_auc") == "random_forest"
    assert select_champion(s, "pr_auc", equivalence_margin=0.01) == "xgboost"  # tie -> best Brier
    assert select_champion(s, "pr_auc", restrict_to_tree_shap=False) == "logistic_regression"


def test_temporal_split_has_embargo_and_no_overlap(workspace):
    t = workspace["table"]
    s = temporal_split(t, 0.2, 0.15, 12, 5, 0.85)
    assert s.train["window_start"].max() + pd.Timedelta(minutes=60) <= s.calibration["window_start"].min()
    assert s.calibration["window_start"].max() + pd.Timedelta(minutes=60) <= s.test["window_start"].min()
    assert abs(s.peak_threshold_kw - s.train["y_future_kw"].quantile(0.85)) < 1e-12  # train-only threshold


def test_walk_forward_is_forward():
    df = pd.DataFrame({"window_start": pd.date_range("2026", periods=1000, freq="5min", tz="UTC")})
    for tr, va in walk_forward_folds(df, 3, 12, 5):
        assert tr["window_start"].max() + pd.Timedelta(minutes=60) <= va["window_start"].min()


def test_metrics_sanity():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["accuracy"] == 1.0
    r = regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.array([2.0, 2.0]))
    assert r["mae"] == 0.5 and r["mase_vs_persistence"] == 1.0
    im = interval_metrics(np.array([1.0, 5.0]), np.array([0.0, 0.0]), np.array([2.0, 2.0]), 0.1)
    assert im["coverage"] == 0.5


def test_paired_bootstrap():
    d, lo, _hi = paired_bootstrap_ci(np.array([0.8, 0.82, 0.81]), np.array([0.7, 0.71, 0.69]))
    assert lo > 0 and d > 0.1 - 1e-9
