import numpy as np
import pandas as pd
import pytest

from decision_engine.explainability import TreeShapExplainer, apply_lever, lever_counterfactual
from decision_engine.models.zoo import make_classifier


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 5)), columns=list("abcde"))
    X.loc[rng.random(3000) < 0.05, "c"] = np.nan
    y = ((X["a"] + 0.5 * X["b"].fillna(0) + rng.normal(0, 0.5, 3000)) > 0.8).astype(int)
    return X, y


@pytest.mark.parametrize("name", ["lightgbm", "xgboost", "random_forest"])
def test_treeshap_additivity(data, name):
    X, y = data
    cfg = {"lightgbm": {"n_estimators": 60, "verbose": -1}}
    m = make_classifier(name, cfg, 0).fit(X, y)
    ex = TreeShapExplainer(m, list(X.columns))
    sv = ex.shap_matrix(X.head(200))
    err = np.abs(ex.base_value + sv.sum(axis=1) - ex.raw_output(X.head(200))).max()
    assert err < 1e-3, err
    imp = ex.global_importance(X.head(500))
    assert imp.iloc[0]["feature"] == "a"  # recovers the true dominant driver


def test_counterfactual_is_verified(data):
    X, y = data
    m = make_classifier("lightgbm", {"lightgbm": {"n_estimators": 60, "verbose": -1}}, 0).fit(X, y)

    def predict(z):
        return m.predict_proba(z)[:, 1]

    x = X[predict(X) > 0.8].head(1)
    lever = {"features": ["a"], "max_reduction": 0.99, "description": "feature a"}
    cf = lever_counterfactual(predict, x, "lower_a", lever, 0.5)
    if cf.achievable:
        z = apply_lever(x, lever, cf.required_change_pct / 100)
        assert predict(z)[0] < 0.5  # the reported change itself flips the decision
    impossible = lever_counterfactual(predict, x, "lower_e", {"features": ["e"], "max_reduction": 0.5}, 0.5)
    assert not impossible.achievable


def test_coupled_lever_moves_totals():
    x = pd.DataFrame({"sub3_wh": [100.0], "power_mean": [3.0], "sub3_share": [0.4]})
    lever = {
        "features": ["sub3_wh", "sub3_share"],
        "coupled_kw_from": "sub3_wh",
        "kw_per_unit": 0.012,
        "coupled_features": ["power_mean"],
    }
    z = apply_lever(x, lever, 0.5)
    assert z["sub3_wh"].iloc[0] == 50.0
    assert z["power_mean"].iloc[0] == pytest.approx(3.0 - 0.5 * 100 * 0.012)
