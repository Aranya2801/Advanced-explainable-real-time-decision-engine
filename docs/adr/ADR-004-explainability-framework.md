# ADR-004: Explainability — exact TreeSHAP + verified counterfactuals + case-based evidence

**Status:** accepted

## Context
Explanations must be mathematically tied to the deployed model, cheap enough to compute for every decision, and
actionable for a non-expert.

## Decision
* Local/global attribution with **native TreeSHAP** (`pred_contribs`), with additivity asserted.
* **Counterfactuals** as minimal changes of *policy-defined levers*, each re-scored by the calibrated model.
* **Historical evidence** from nearest past situations and their real outcomes.
* PDP/ICE and permutation importance for global analysis; LIME not used for tree models (redundant with exact SHAP, adds variance).

## Alternatives
KernelSHAP (model-agnostic, slow, approximate); LIME; DiCE-style optimisation-based counterfactuals (more general,
heavier, harder to keep actionable); attention/saliency (not applicable).

## Consequences
+ Exact, fast (~ms), auditable explanations. − Bound to tree models; switching champion family requires the generic explainer path.
