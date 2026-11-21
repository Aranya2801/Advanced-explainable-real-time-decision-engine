# Explainability Engine

Every decision carries four complementary, *model-grounded* explanations.

| question | method | grounding |
|---|---|---|
| Why this prediction? (local) | **TreeSHAP** via the booster's native `pred_contribs` | exact: `base + Σφ = f_raw(x)` (max error ~1e-6, float32), asserted at train time and in tests |
| What drives the model? (global) | mean \|SHAP\| on hold-out, permutation importance, **PDP + ICE** | research report §7 compares them (rank agreement) |
| What would change the decision? | **verified counterfactuals** | every candidate is re-scored by the deployed calibrated model; the reported change is itself re-checked after rounding |
| Has this happened before? | **case-based evidence**: k=10 nearest training situations in standardised top-SHAP-feature space, with their *actual* outcomes | real historical rows, not generated text |

## Output space

SHAP values are reported in the raw margin (log-odds for XGBoost/LightGBM; probability for random
forests) and the space is stated in every payload (`output_space`). Calibration is a monotone map of the
raw margin, so signs and rankings carry over; magnitudes are not probabilities.

## Counterfactual levers

Levers are defined in the *policy* (they are business actions, not model internals):

* `reduce_current_load` — a sustained relative reduction of household load over the past hour; scales the
  coupled features together (current aggregates, last-hour lags, 1-h mean, EWM, interactions).
* `reduce_flexible_appliances` — reduce the sub-meter-3 circuit (water heater / HVAC / EV) and remove its kW
  from total-load features (`coupled_kw_from`).

Search: bisection for the **minimal** relative change that crosses the decision threshold, bounded by
`max_reduction`; if not achievable the explanation says so ("even 60% would not suffice"). A second
search reports single-feature counterfactuals for the top SHAP features (excluding deterministic calendar
features), labelled actionable / not actionable, with values restricted to the training [p1, p99] envelope.

**Evaluation** (research report §7): achievability rate, median required change, **validity** (the reported
change flips the decision when re-scored) and **plausibility** (changed features stay inside the training envelope).

## Explanation quality metrics

* **Faithfulness — deletion test:** replace the top-k \|SHAP\| features with training medians vs k random
  features; faithful attributions move the output much more.
* **Stability:** Spearman correlation and top-5 Jaccard of \|SHAP\| under 1% input noise.
* **Global agreement:** SHAP vs permutation importance.

## Why not LIME?

For tree ensembles TreeSHAP is exact and deterministic; LIME's sampled local surrogate adds variance and
a kernel-width hyper-parameter without adding fidelity. LIME would be the right tool for a non-tree champion
(e.g. if the MLP ever won); the explainer interface is model-agnostic for that reason (ADR-004).

## Known limitations

* Lever counterfactuals assume proportional co-movement of grouped features; a real behaviour change could
  move features differently. Out-of-envelope candidates are flagged (`within_training_envelope`).
* SHAP explains the model, not the world: a feature can be important because it is a good *proxy*.
* Correlated features share credit in TreeSHAP's path-dependent attribution (e.g. `power_mean` and
  `unmetered_kw`); interpret families, not single features.
