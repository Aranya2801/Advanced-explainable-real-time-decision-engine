import numpy as np
import pandas as pd

from decision_engine.monitoring import DriftMonitor, PageHinkley, js_divergence, psi
from decision_engine.monitoring.drift import calibrate_page_hinkley, calibration_residual


def test_psi_and_js_detect_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.02
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25
    assert js_divergence(a, rng.normal(2.0, 1, 5000)) > js_divergence(a, rng.normal(0.1, 1, 5000))


def test_null_calibration_suppresses_autocorrelation_false_alarms():
    rng = np.random.default_rng(1)
    n = 20000
    slow = np.zeros(n)  # persistent AR(1) feature (like a rolling mean): autocorrelated but stationary
    eps = rng.normal(0, 0.2, n)
    for i in range(1, n):
        slow[i] = 0.995 * slow[i - 1] + eps[i]
    df = pd.DataFrame(
        {"window_start": pd.date_range("2026", periods=n, freq="5min", tz="UTC"), "slow": slow, "meter_id": "m"}
    )
    ref = df.sample(3000, random_state=0)
    mon = DriftMonitor(ref, ["slow"])
    starts = range(1000, 19000, 600)
    fixed = sum(mon.compute(df.iloc[s : s + 288])["features"][0]["status"] == "ALERT" for s in starts)
    mon.calibrate_null(df, block_rows=288)
    calibrated = sum(mon.compute(df.iloc[s : s + 288])["features"][0]["status"] == "ALERT" for s in starts)
    assert fixed > len(starts) // 3  # textbook thresholds fire on in-distribution blocks
    assert calibrated <= max(1, fixed // 5)  # null calibration removes most false alarms
    block = df.iloc[5000:5288]
    shifted = block.assign(slow=block["slow"] + 12 * df["slow"].std())
    assert mon.compute(shifted)["features"][0]["status"] == "ALERT"  # real shift still caught


def test_importance_weighting():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000), "meter_id": "m"})
    cur = pd.DataFrame({"a": rng.normal(3, 1, 500), "b": rng.normal(size=500), "meter_id": "m"})
    low = DriftMonitor(ref, ["a", "b"], importance={"a": 0.01, "b": 0.99}).compute(cur)
    high = DriftMonitor(ref, ["a", "b"], importance={"a": 0.9, "b": 0.1}).compute(cur)
    assert low["overall"] != "ALERT" and high["overall"] == "ALERT"


def test_calibration_residual_zero_mean_under_null():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=200000)
    y = (rng.uniform(size=200000) < p).astype(int)
    assert abs(np.mean([calibration_residual(a, b) for a, b in zip(p[:20000], y[:20000], strict=True)])) < 0.005


def test_page_hinkley_detects_shift_not_null():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 0.3, size=5000)
    lam = calibrate_page_hinkley(p, 0.005, stream_len=1000, n_sims=100)
    ph = PageHinkley(0.005, lam, 30, known_mean=0.0)
    null_alarms = sum(ph.update(calibration_residual(pi, int(rng.uniform() < pi))) for pi in p[:1000])
    assert null_alarms <= 1
    ph2 = PageHinkley(0.005, lam, 30, known_mean=0.0)
    drift = [ph2.update(calibration_residual(pi, int(rng.uniform() < min(1, pi + 0.4)))) for pi in p[:1000]]
    assert any(drift)
