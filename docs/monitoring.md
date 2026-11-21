# Monitoring: Data Drift, Concept Drift, Performance, Observability

## 1. Data drift

Per stochastic feature (calendar/tariff features are deterministic and excluded): **PSI**
(reference-quantile bins), **two-sample KS**, **Jensen-Shannon divergence**, mean/std deltas, plus
categorical PSI on `meter_id` frequencies.

### Null-calibrated thresholds (why textbook PSI thresholds fail here)

Time-series features are autocorrelated. A weekly rolling mean barely moves within one day, so *any*
short live window sits in a narrow slice of the pooled reference and PSI explodes — textbook thresholds
(0.1 / 0.25) flagged **every** in-distribution training day in our experiment. We therefore estimate, at
training time, each feature's PSI distribution over random **contiguous in-distribution blocks** of the
live-window size and alert only beyond its 99th percentile (warn at 95th), floored at 0.1 / 0.25. Result
(research §8): false-alarm days drop to ~0 while the injected voltage shift is still caught on its first day.

*Limitation:* for extremely persistent features (random-walk-like) PSI on short windows saturates and the
calibrated threshold becomes uninformative; such features need longer windows or residual-based tests.

### Importance-weighted drift impact

`drift_impact = Σ importance_share(f) over ALERT features (+½ for WARN)`, with importance = share of mean
\|SHAP\|. The overall status is ALERT only if drifting features carry ≥ 10% of the model's attribution mass.
A large shift in a feature the model ignores is *reported* but does not, by itself, invalidate decisions.

## 2. Concept drift

Labels arrive with a 60-minute delay; the processor keeps pending predictions per meter and joins the
realised outcome when the horizon elapses. On the resolved stream it runs a **Page-Hinkley test on the
calibration residual**

```
r_t = (p_t − y_t)² − p_t(1 − p_t)        E[r_t] = 0  if the model is calibrated & in distribution
```

with known null mean 0 (so drift present from the start of a stream is not absorbed into a running mean).
λ is set by **Monte-Carlo simulation under the model's own calibrated null** (Y ~ Bernoulli(p)), giving
≈1% false-alarm probability per 2016 windows. No reference period is needed.

## 3. Adaptive uncertainty

Adaptive Conformal Inference updates α_t online from realised coverage (γ = 0.005), restoring nominal
interval coverage under drift; `aci_alpha_t` is exported as a monitoring signal (α_t ≪ α means the
model has become less accurate and intervals are being widened).

## 4. Model performance

Rolling metrics on resolved predictions (Brier, ECE, F1, ROC/PR-AUC, MAE, interval coverage) **by model
version × meter × tariff period**, persisted to `model_metrics`; offline hold-out metrics live in the bundle.

## 5. Data quality

Streaming: invalid / warning rates, violation counts by rule, duplicates, late drops, freshness.
Batch: Pandera failure report, completeness per field, quarantine table.

## 6. Observability

* **Structured JSON logs** with `request_id`, `event_id`, service, severity, latency, model version, errors.
* `GET /metrics` — Prometheus (request counters, latency histograms, stream counters).
* `GET /api/v1/metrics`, `/api/v1/stream/status` — per-stage latency percentiles, counters, watermarks,
  DQ, drift, ACI, online performance.
* `system_metrics` table — periodic stream snapshots for the dashboard (works without Redis).
* `X-Request-ID` propagated / generated per request; `X-Response-Time-ms` header.
