import numpy as np

from decision_engine.anomaly_detection import ECDF, AnomalyEnsemble


def test_ecdf():
    e = ECDF(np.arange(100.0))
    assert e(np.array([-1.0, 49.5, 1000.0])).tolist() == [0.0, 0.5, 1.0]


def test_ensemble_ranks_injected_outliers_high(workspace, cfg):
    t = workspace["table"].dropna(subset=["power_lag_288"]).iloc[:6000].copy()
    ens = AnomalyEnsemble(cfg.model["anomaly"], seed=0).fit(t)
    test = t.sample(400, random_state=1).copy()
    idx = test.index[:20]
    test.loc[idx, ["power_mean", "power_max", "unmetered_kw", "intensity_mean"]] *= 6
    s = ens.score(test)
    assert s.loc[idx, "anomaly_score"].mean() > s.drop(idx)["anomaly_score"].mean() + 0.2
    assert s["anomaly_score"].between(0, 1).all()


def test_cusum_state_is_per_meter(workspace, cfg):
    data = workspace["table"].dropna(subset=["power_lag_288"]).iloc[:3000]
    ens = AnomalyEnsemble({**cfg.model["anomaly"], "detectors": ["robust_zscore", "cusum"]}, seed=0).fit(data)
    t = workspace["table"].tail(9).copy()
    ens.score(t, stateful=True, update_state=True)
    assert set(ens.cusum_states) == set(t["meter_id"])
    before = dict(ens.cusum_states)
    ens.score(t, stateful=True, update_state=False)
    assert ens.cusum_states == before  # read-only scoring (API) never mutates stream state
