import numpy as np
import pandas as pd

from decision_engine.features import FeatureRegistry, OnlineFeatureStore, compute_features, make_targets
from decision_engine.preprocessing.windowing import AGG_COLUMNS


def test_registry_matches_transformer_output(workspace):
    reg = FeatureRegistry(workspace["cfg"].features)
    feats = compute_features(workspace["lakehouse"].read("processed", "windows"), workspace["cfg"])
    reg.assert_matches(feats)
    for d in reg.definitions.values():
        assert d.leakage_risk in {"none", "low", "medium"}
        assert d.meaning and d.transformation and d.missing_strategy


def test_features_are_causal(workspace):
    """Altering the future must not change features at time t (no leakage)."""
    cfg = workspace["cfg"]
    win = workspace["lakehouse"].read("processed", "windows")
    g = win[win["meter_id"] == "meter-001"].reset_index(drop=True)
    cut = len(g) - 300
    base = compute_features(g, cfg)
    mod = g.copy()
    mod.loc[cut + 1 :, "power_mean"] = mod.loc[cut + 1 :, "power_mean"] * 7 + 3
    after = compute_features(mod, cfg)
    cols = [c for c in base.columns if c not in ("meter_id", "window_start")]
    pd.testing.assert_frame_equal(base.loc[:cut, cols], after.loc[:cut, cols])


def test_targets_are_strictly_future(workspace):
    win = workspace["lakehouse"].read("processed", "windows")
    g = win[win["meter_id"] == "meter-002"].reset_index(drop=True)
    t = make_targets(g, 12)
    i = 500
    expected = g["power_mean"].iloc[i + 1 : i + 13].mean()
    assert abs(t["y_future_kw"].iloc[i] - expected) < 1e-9


def test_online_offline_parity(workspace):
    cfg = workspace["cfg"]
    win = workspace["lakehouse"].read("processed", "windows")
    g = win[win["meter_id"] == "meter-003"].reset_index(drop=True)
    names = FeatureRegistry(cfg.features).names(("base", "auxiliary"))
    offline = compute_features(g, cfg).set_index("window_start")
    tariff = cfg.policy["tariff"]
    store = OnlineFeatureStore(names, cfg.window_minutes, tariff["peak_hours"], history=2100)
    store.warm_start(g.iloc[:-20])
    for row in g.iloc[-20:][["meter_id", "window_start", *AGG_COLUMNS]].to_dict("records"):
        on = store.update(row)
        off = offline.loc[row["window_start"]]
        for n in names:
            a, b = on[n], off[n]
            if a is None or pd.isna(b):
                assert a is None and pd.isna(b), n
            else:
                assert np.isclose(a, b, rtol=1e-6, atol=1e-6), (n, a, b)
