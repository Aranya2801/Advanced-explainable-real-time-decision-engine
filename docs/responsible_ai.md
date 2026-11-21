# Responsible AI

> **Automated recommendations must not blindly replace human judgement in high-impact decisions.**
> This system is an advisor. It states its uncertainty, explains itself, abstains when unreliable, and
> records everything so a human can review and overrule it.

## Human-in-the-loop design
* Actions are *recommendations* with a plain-language description; disruptive actions are rate-limited by a daily
  comfort budget and downgraded when confidence is low.
* The engine **abstains** (`HOLD_FOR_REVIEW`) on data-quality failure, missing model, or drift with low confidence,
  and routes anomalies to **investigation** instead of acting on them.
* The policy (costs, guardrails, levers) is human-owned, versioned configuration — not learned.

## Uncertainty communication
Probability, uncertainty and confidence are shown separately (decision-engine.md §4). Intervals carry their target
coverage; empirical coverage is monitored and restored online by ACI.

## Explainability limitations
SHAP explains model behaviour, not causality; counterfactuals are model-verified but rely on lever assumptions;
historical evidence shows similar past situations, which may not be representative after drift.

## Failure scenarios & out-of-distribution behaviour
See `failure_modes.md`. OOD inputs surface as high anomaly percentiles, wide conformal intervals, ensemble
disagreement and drift alerts — all of which lower confidence and can trigger abstention. Tree models extrapolate
flat outside the training range; this is visible in PDP/ICE plots.

## Privacy
Minute-level electricity data can reveal occupancy, routines and appliance use. For real deployments:
data minimisation (store aggregates where possible), local processing (the stack runs on a home server),
access control on the API (`API_KEY`), retention limits on raw events, and informed consent of all residents.

## Fairness
No personal attributes are used. Across households, tariff-driven nudges can disproportionately burden people who
cannot shift consumption; any multi-household use must evaluate outcomes per segment and allow opt-outs.

## Safety boundaries
Never connect recommendations to loads that provide safety or medical functions; keep any automated actuation
reversible and overridable.

## Accountability
Every decision is reproducible from its stored inputs and versions and is covered by a tamper-evident audit chain.
