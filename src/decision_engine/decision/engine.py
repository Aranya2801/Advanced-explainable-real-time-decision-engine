"""Decision Intelligence layer — *ML predicts, the policy decides.*

The engine never looks inside a model. It consumes a ``DecisionContext`` (calibrated
probability, conformal interval, anomaly percentile, data-quality and drift status) and a
versioned ``DecisionPolicy`` (tariffs, action costs/effects, guardrails), and returns the
action minimising **expected cost**, subject to guardrails evaluated first.

Expected cost of action *a* (one-hour horizon):

    E[C(a)] = inconvenience(a) + P(peak) · C_peak · (1 − reduction(a))
    C_peak  = excess_kW · (energy_price + demand_charge)

where ``excess_kW`` is the forecast excess over the peak threshold, floored by half the
conformal upper-tail excess so that an uncertain forecast is not treated as harmless.

Three quantities are kept deliberately distinct:

* **probability** — calibrated P(peak) from the model (a frequency claim);
* **uncertainty** — conformal interval width / conformal set / ensemble std (how
  wide the plausible outcomes are);
* **confidence** — this engine's trust in *its own decision*, combining class
  certainty, conformal set size, ensemble agreement, data completeness and drift.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from decision_engine.schemas import Action, RiskLevel
from decision_engine.uncertainty.calibration import binary_entropy


@dataclass
class DecisionPolicy:
    spec: dict[str, Any]

    @property
    def version(self) -> str:
        return str(self.spec["policy_version"])

    @property
    def tariff(self) -> dict[str, Any]:
        return dict(self.spec["tariff"])

    @property
    def rules(self) -> dict[str, Any]:
        return dict(self.spec["rules"])

    def action(self, a: Action) -> dict[str, Any]:
        return dict(self.spec["actions"][a.value])

    def risk_level(self, score: float) -> RiskLevel:
        level = RiskLevel.LOW
        for name, thr in sorted(self.spec["risk_levels"].items(), key=lambda kv: kv[1]):
            if score >= thr:
                level = RiskLevel(name)
        return level


@dataclass
class DecisionContext:
    meter_id: str
    day: date
    peak_probability: float
    forecast_kw: float
    interval_low_kw: float
    interval_high_kw: float
    peak_threshold_kw: float
    conformal_set: list[int]
    ensemble_std: float
    anomaly_score: float
    anomaly_top_detector: str | None
    completeness: float
    dq_status: str
    drift_status: str
    in_or_near_peak: bool
    decision_threshold: float = 0.5


@dataclass
class DecisionOutcome:
    action: Action
    decision: str
    risk_score: float
    risk_level: RiskLevel
    confidence: float
    expected_costs: dict[str, float]
    expected_impact: dict[str, float]
    reasoning: list[str]
    guardrails_triggered: list[str]


@dataclass
class DecisionEngine:
    policy: DecisionPolicy
    _disruptive_count: dict[tuple[str, date], int] = field(default_factory=lambda: defaultdict(int))

    # ------------------------------------------------------------------ components
    def confidence(self, ctx: DecisionContext) -> tuple[float, dict[str, float]]:
        parts = {
            "class_certainty": 1.0 - binary_entropy(ctx.peak_probability),
            "conformal_set": 1.0 if len(ctx.conformal_set) == 1 else 0.6,
            "ensemble_agreement": 1.0 - 0.5 * min(1.0, ctx.ensemble_std / 0.15),
            "data_completeness": max(0.0, min(1.0, ctx.completeness)),
            "drift": {"OK": 1.0, "WARN": 0.85}.get(ctx.drift_status, 0.6),
        }
        c = 1.0
        for v in parts.values():
            c *= v
        return float(max(0.0, min(1.0, c))), parts

    def peak_cost(self, ctx: DecisionContext) -> tuple[float, float]:
        t = self.policy.tariff
        thr = ctx.peak_threshold_kw
        excess = max(ctx.forecast_kw - thr, 0.5 * max(ctx.interval_high_kw - thr, 0.0), 0.1)
        price = t["peak_price_per_kwh"] if ctx.in_or_near_peak else t["offpeak_price_per_kwh"]
        return excess * (price + t["demand_charge_per_kw"]), excess

    def risk_score(self, ctx: DecisionContext, excess_kw: float) -> float:
        severity = min(1.0, 0.5 + excess_kw / max(ctx.peak_threshold_kw, 1e-6))
        return float(min(1.0, ctx.peak_probability * severity))

    # ------------------------------------------------------------------ decide
    def decide(self, ctx: DecisionContext, commit: bool = True) -> DecisionOutcome:
        rules = self.policy.rules
        p = ctx.peak_probability
        c_peak, excess = self.peak_cost(ctx)
        costs: dict[str, float] = {}
        for a in (Action.NO_ACTION, Action.SHIFT_FLEXIBLE_LOAD, Action.REDUCE_LOAD_NOW):
            spec = self.policy.action(a)
            costs[a.value] = spec["inconvenience_cost"] + p * c_peak * (1 - spec["peak_reduction"])
        best = min((Action.NO_ACTION, Action.SHIFT_FLEXIBLE_LOAD, Action.REDUCE_LOAD_NOW), key=lambda a: costs[a.value])
        conf, conf_parts = self.confidence(ctx)
        risk = self.risk_score(ctx, excess)
        level = self.policy.risk_level(risk)
        reasons = [
            f"Calibrated P(peak in next hour) = {p:.2f} (decision threshold {ctx.decision_threshold:.2f}).",
            f"Forecast mean load {ctx.forecast_kw:.2f} kW, 90% conformal interval "
            f"[{ctx.interval_low_kw:.2f}, {ctx.interval_high_kw:.2f}] kW vs peak threshold "
            f"{ctx.peak_threshold_kw:.2f} kW.",
            f"Cost if a peak occurs ≈ {c_peak:.2f} (excess {excess:.2f} kW, "
            f"{'peak' if ctx.in_or_near_peak else 'off-peak'} tariff).",
            "Expected cost per action: " + ", ".join(f"{k}={v:.3f}" for k, v in costs.items()) + ".",
        ]
        guardrails: list[str] = []
        action = best

        if rules.get("abstain_on_data_quality_failure") and (ctx.dq_status == "FAIL" or ctx.completeness < 0.5):
            action = Action.HOLD_FOR_REVIEW
            guardrails.append("data_quality")
            reasons.append(
                f"Guardrail: data quality {ctx.dq_status}, completeness {ctx.completeness:.0%} "
                "— abstaining rather than acting on unreliable inputs."
            )
        elif ctx.anomaly_score >= rules["anomaly_investigate_percentile"]:
            action = Action.INVESTIGATE_ANOMALY
            guardrails.append("anomaly")
            reasons.append(
                f"Guardrail: anomaly percentile {ctx.anomaly_score:.3f} ≥ "
                f"{rules['anomaly_investigate_percentile']} (strongest detector: "
                f"{ctx.anomaly_top_detector}). Cost-optimal action would have been {best.value}."
            )
        elif ctx.drift_status == "ALERT" and conf < rules["abstain_on_drift_alert_with_low_confidence"]:
            action = Action.HOLD_FOR_REVIEW
            guardrails.append("drift")
            reasons.append(f"Guardrail: drift ALERT with low decision confidence {conf:.2f} — human review.")
        elif action == Action.REDUCE_LOAD_NOW:
            key = (ctx.meter_id, ctx.day)
            if conf < rules["min_confidence_for_disruptive_action"]:
                action = Action.SHIFT_FLEXIBLE_LOAD
                guardrails.append("low_confidence_downgrade")
                reasons.append(
                    f"Downgraded REDUCE→SHIFT: confidence {conf:.2f} below "
                    f"{rules['min_confidence_for_disruptive_action']}."
                )
            elif self._disruptive_count[key] >= rules["max_disruptive_actions_per_day"]:
                action = Action.SHIFT_FLEXIBLE_LOAD
                guardrails.append("comfort_budget")
                reasons.append("Downgraded REDUCE→SHIFT: daily comfort budget for disruptive actions used.")
            elif commit:
                self._disruptive_count[key] += 1

        chosen_cost = costs.get(action.value, costs[Action.NO_ACTION.value])
        impact = {
            "expected_cost_no_action": round(costs[Action.NO_ACTION.value], 4),
            "expected_cost_chosen": round(chosen_cost, 4),
            "expected_savings": round(costs[Action.NO_ACTION.value] - chosen_cost, 4),
            "expected_peak_kw_avoided": round(p * excess * self.policy.action(action).get("peak_reduction", 0.0), 4),
        }
        reasons.append(
            f"Decision confidence {conf:.2f} = " + " × ".join(f"{k} {v:.2f}" for k, v in conf_parts.items()) + "."
        )
        label = {
            Action.NO_ACTION: "NORMAL",
            Action.SHIFT_FLEXIBLE_LOAD: f"PEAK RISK {level.value}",
            Action.REDUCE_LOAD_NOW: f"PEAK RISK {level.value}",
            Action.INVESTIGATE_ANOMALY: "ANOMALY",
            Action.HOLD_FOR_REVIEW: "ABSTAIN",
        }[action]
        return DecisionOutcome(
            action, label, risk, level, conf, {k: round(v, 4) for k, v in costs.items()}, impact, reasons, guardrails
        )


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
