import numpy as np

from decision_engine.models.metrics import expected_calibration_error
from decision_engine.uncertainty import (
    AdaptiveConformal,
    ConformalClassifier,
    ProbabilityCalibrator,
    SplitConformalRegressor,
    conformal_quantile,
)


def test_split_conformal_marginal_coverage():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(30):
        y_cal, y_test = rng.normal(size=500), rng.normal(size=2000)
        c = SplitConformalRegressor(0.1, normalised=False).fit(y_cal, np.zeros(500))
        lo, hi = c.interval(np.zeros(2000))
        lo = np.zeros(2000) - c.q_hat  # disable non-negativity clip for symmetric test
        covs.append(((y_test >= lo) & (y_test <= hi)).mean())
    assert np.mean(covs) >= 0.89  # finite-sample guarantee >= 1 - alpha (up to MC noise)


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 101, dtype=float)
    assert conformal_quantile(s, 0.1) == 91.0  # ceil(101*0.9)=91st smallest


def test_aci_restores_coverage_under_shift():
    rng = np.random.default_rng(1)
    y_cal = 10 + rng.normal(size=500)
    base = SplitConformalRegressor(0.1, normalised=False).fit(y_cal, np.full(500, 10.0))
    aci = AdaptiveConformal(base, np.abs(y_cal - 10), target_alpha=0.1, gamma=0.01)
    static_lo, static_hi = base.interval(np.array([10.0]))
    hits, static_hits = [], []
    for _ in range(4000):
        y = 10 + rng.normal(scale=2.0)  # noise doubles after calibration (non-exchangeable)
        lo, hi = aci.interval(10.0, None)
        hits.append(lo <= y <= hi)
        static_hits.append(static_lo[0] <= y <= static_hi[0])
        aci.update(y, 10.0, None, lo, hi)
    assert np.mean(static_hits) < 0.75  # split conformal under-covers after the shift
    assert np.mean(hits[-2000:]) > 0.86
    assert aci.alpha_t < 0.1  # intervals widened


def test_conformal_classifier_sets():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=3000)
    y = (rng.uniform(size=3000) < p).astype(int)
    cc = ConformalClassifier(0.1).fit(y[:1500], p[:1500])
    sets = [cc.predict_set(x) for x in p[1500:]]
    cov = np.mean([yy in s for yy, s in zip(y[1500:], sets, strict=True)])
    assert cov >= 0.87
    assert any(len(s) == 2 for s in sets)  # ambiguous region -> both labels


def test_calibrators_reduce_ece():
    rng = np.random.default_rng(3)
    true_p = rng.uniform(size=6000)
    y = (rng.uniform(size=6000) < true_p).astype(int)
    over = true_p**3  # systematically under-confident scores
    before = expected_calibration_error(y[3000:], over[3000:])
    for m in ("isotonic", "sigmoid"):
        cal = ProbabilityCalibrator(m).fit(over[:3000], y[:3000])
        assert expected_calibration_error(y[3000:], cal.transform(over[3000:])) < before / 2


def test_ece_zero_for_perfect_calibration():
    rng = np.random.default_rng(4)
    p = rng.uniform(size=200000)
    y = (rng.uniform(size=200000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
