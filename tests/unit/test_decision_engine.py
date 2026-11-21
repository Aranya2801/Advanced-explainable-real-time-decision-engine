from datetime import date

import pytest
import yaml

from decision_engine.config import PROJECT_ROOT
from decision_engine.decision import DecisionContext, DecisionEngine, DecisionPolicy
from decision_engine.schemas import Action, RiskLevel


@pytest.fixture()
def engine():
    return DecisionEngine(DecisionPolicy(yaml.safe_load((PROJECT_ROOT / "config/decision_policy.yaml").read_text())))


def ctx(**kw):
    base = {
        "meter_id": "m",
        "day": date(2026, 1, 1),
        "peak_probability": 0.05,
        "forecast_kw": 1.0,
        "interval_low_kw": 0.6,
        "interval_high_kw": 1.4,
        "peak_threshold_kw": 2.8,
        "conformal_set": [0],
        "ensemble_std": 0.01,
        "anomaly_score": 0.5,
        "anomaly_top_detector": "lof",
        "completeness": 1.0,
        "dq_status": "OK",
        "drift_status": "OK",
        "in_or_near_peak": False,
    }
    base.update(kw)
    return DecisionContext(**base)


def test_low_risk_no_action(engine):
    out = engine.decide(ctx())
    assert out.action == Action.NO_ACTION and out.risk_level == RiskLevel.LOW


def test_high_risk_chooses_cost_minimising_action(engine):
    out = engine.decide(
        ctx(peak_probability=0.95, forecast_kw=4.5, interval_high_kw=6.0, conformal_set=[1], in_or_near_peak=True)
    )
    assert out.action == Action.REDUCE_LOAD_NOW
    costs = out.expected_costs
    assert costs["REDUCE_LOAD_NOW"] == min(costs.values())
    assert out.expected_impact["expected_savings"] > 0


def test_expected_cost_formula(engine):
    c = ctx(peak_probability=0.4, forecast_kw=3.8, interval_high_kw=5.0)
    c_peak, excess = engine.peak_cost(c)
    assert excess == pytest.approx(1.1)  # max(3.8-2.8, 0.5*(5-2.8)=1.1, 0.1)
    out = engine.decide(c, commit=False)
    p = engine.policy
    shift = p.action(Action.SHIFT_FLEXIBLE_LOAD)
    assert out.expected_costs["SHIFT_FLEXIBLE_LOAD"] == pytest.approx(
        shift["inconvenience_cost"] + 0.4 * c_peak * (1 - shift["peak_reduction"]), abs=1e-4
    )


def test_guardrail_data_quality_abstains(engine):
    out = engine.decide(ctx(peak_probability=0.95, forecast_kw=5, completeness=0.3))
    assert out.action == Action.HOLD_FOR_REVIEW and "data_quality" in out.guardrails_triggered


def test_guardrail_anomaly_investigates(engine):
    out = engine.decide(ctx(anomaly_score=0.999))
    assert out.action == Action.INVESTIGATE_ANOMALY


def test_guardrail_drift_with_low_confidence(engine):
    out = engine.decide(ctx(peak_probability=0.5, forecast_kw=3.2, drift_status="ALERT", conformal_set=[0, 1]))
    assert out.action == Action.HOLD_FOR_REVIEW


def test_comfort_budget_downgrades(engine):
    hi = {
        "peak_probability": 0.97,
        "forecast_kw": 5.0,
        "interval_high_kw": 6.0,
        "conformal_set": [1],
        "in_or_near_peak": True,
    }
    acts = [engine.decide(ctx(**hi)).action for _ in range(10)]
    budget = engine.policy.rules["max_disruptive_actions_per_day"]
    assert acts.count(Action.REDUCE_LOAD_NOW) == budget
    assert acts[-1] == Action.SHIFT_FLEXIBLE_LOAD


def test_confidence_bounds_and_monotonicity(engine):
    c_sure, _ = engine.confidence(ctx(peak_probability=0.01))
    c_unsure, _ = engine.confidence(ctx(peak_probability=0.5, conformal_set=[0, 1]))
    assert 0 <= c_unsure < c_sure <= 1


def test_reasoning_cites_real_numbers(engine):
    out = engine.decide(ctx(peak_probability=0.37))
    assert any("0.37" in r for r in out.reasoning)
