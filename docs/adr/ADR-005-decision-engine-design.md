# ADR-005: Decision engine — expected-cost optimisation behind ordered guardrails, separate from the model

**Status:** accepted

## Context
A probability is not a decision. The best action depends on tariffs, inconvenience, the asymmetric cost of missing a peak,
data quality and how much the model can be trusted right now.

## Decision
A standalone `DecisionEngine` consumes calibrated probabilities and uncertainty and a versioned YAML policy. It minimises
expected cost over actions, after ordered guardrails (data quality → anomaly → drift+confidence → confidence/comfort
downgrades). Confidence is a separate, documented composite. Every decision stores model, feature and policy versions.

## Alternatives
Thresholding the probability (ignores costs; worse realised savings — research §4); reinforcement learning (needs an
interaction loop and a reward model we cannot validate offline; unsafe to learn on a real household); a rules-only system (no
probabilistic reasoning).

## Consequences
+ Policy changes without retraining; realised-cost evaluation possible; transparent reasoning traces.
− Action effects (`peak_reduction`) are assumptions — must be validated with real interventions.
