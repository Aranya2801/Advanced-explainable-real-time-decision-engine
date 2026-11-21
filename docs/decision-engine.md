# Decision Engine

> **ML predicts. Decision Intelligence decides.**

The model answers *"what is likely to happen and how sure can we be?"*. The decision engine answers
*"given that, what should be done, at what cost, and is it safe to act?"*. They are separate modules
with separate versions (`model_version`, `policy_version`), so a business rule change never requires
retraining, and a model upgrade never silently changes the rules.

## 1. Inputs (`DecisionContext`)

calibrated P(peak), forecast + conformal interval, conformal set, ensemble std, anomaly percentile and
strongest detector, window completeness, data-quality status, drift status, tariff context.

## 2. Expected-cost optimisation

For actions *a* ∈ {NO_ACTION, SHIFT_FLEXIBLE_LOAD, REDUCE_LOAD_NOW}:

```
E[C(a)] = inconvenience(a) + P(peak) · C_peak · (1 − reduction(a))
C_peak  = excess_kW · (energy_price(t) + demand_charge)
excess_kW = max( ŷ − τ,  ½·(upper_90 − τ),  0.1 )
```

The conformal upper tail enters `excess_kW` so that an *uncertain* forecast near the threshold is
not treated as harmless. All coefficients live in `config/decision_policy.yaml`.

## 3. Guardrails (evaluated before cost minimisation, in priority order)

| # | guardrail | effect |
|---|---|---|
| 1 | data quality FAIL or completeness < 50% | HOLD_FOR_REVIEW (abstain) |
| 2 | anomaly percentile ≥ 0.985 | INVESTIGATE_ANOMALY (the cost-optimal action is still reported) |
| 3 | drift ALERT and confidence < 0.35 | HOLD_FOR_REVIEW |
| 4 | REDUCE requested but confidence < 0.25 | downgrade to SHIFT |
| 5 | REDUCE requested but daily comfort budget used | downgrade to SHIFT |

The research report quantifies what each guardrail costs (savings) and buys (fewer disruptive
actions, human review of anomalies) and traces the Pareto frontier of guardrail settings.

## 4. Confidence ≠ Probability ≠ Uncertainty

| quantity | meaning | source |
|---|---|---|
| **Probability** | calibrated frequency claim: "in situations like this, a peak follows ~p of the time" | classifier + Platt/isotonic calibration (ECE reported) |
| **Uncertainty** | spread of plausible outcomes / model disagreement | conformal interval (coverage-guaranteed), conformal set {0}/{1}/{0,1}, bootstrap-ensemble std |
| **Confidence** | the engine's trust in *this decision* | `class_certainty × conformal_set × ensemble_agreement × completeness × drift` ∈ [0,1] |

A probability of 0.5 is perfectly calibrated *and* a low-confidence decision. A probability of 0.02
with a 90% conformal set of {0} is a high-confidence NO_ACTION. Confidence is a heuristic composite
(documented factors, not a probability) and is used only for guardrails.

## 5. Risk score

`risk = P(peak) · min(1, 0.5 + excess_kW / τ)` ∈ [0, 1] — probability weighted by severity; mapped
to LOW / MEDIUM / HIGH / CRITICAL by policy thresholds.

## 6. Output — the structured decision (`DecisionRecord`)

decision · recommended action + description · risk score/level · confidence · prediction (probability,
raw score, forecast, interval, conformal set, ensemble std, difficulty σ̂) · anomaly score + per-detector
percentiles · expected impact (cost without action, cost with action, savings, kW avoided) · expected
cost per action · numeric reasoning trace · top SHAP factors · verified counterfactuals · historical
evidence (k nearest past situations and their real outcomes) · data-quality and drift status · model /
feature / policy versions · the full input feature vector · per-stage latency · timestamp · decision id.

## 7. Auditability

Each decision is stored in `decisions` (queryable columns + full JSON) with prediction, explanation and
features rows, and an `audit_logs` entry whose SHA-256 covers its content and the previous entry's hash.
`GET /api/v1/decisions/{id}` returns the record and its audit trail; `GET /api/v1/audit/verify` checks
the chain. `tests/integration/test_database.py::test_reproducibility_from_stored_inputs` re-runs stored
inputs through the same model + policy and reproduces the decision.
