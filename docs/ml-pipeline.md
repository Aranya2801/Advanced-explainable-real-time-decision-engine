# ML Pipeline

## 1. Prediction tasks

At the end of every 5-minute window *t* for each meter:

* **Classification** `y_peak(t) = 1[ mean load over windows (t, t+12] > τ ]` — "will the next hour be a peak?"
  τ = 85th percentile of the training-period target (computed on **train only**).
* **Regression** `y_future_kw(t)` = that mean load, with a conformal prediction interval.

## 2. Leakage prevention (checklist)

| risk | control | test |
|---|---|---|
| random splits on time series | strictly chronological train / calibration / test | `test_temporal_split_has_embargo_and_no_overlap` |
| target window overlapping the next split | embargo = horizon (12 windows) between splits and folds | same + `test_walk_forward_is_forward` |
| features using the future | all lags / rolling / EWM are causal | `test_features_are_causal` (perturbing the future leaves past features unchanged) |
| target using the present | target = windows t+1…t+12 only | `test_targets_are_strictly_future` |
| label definition from full data | τ estimated on train only | asserted in split test |
| preprocessing fitted on all data | imputers / scalers inside sklearn pipelines, fit per fold | by construction |
| calibration / conformal fitted on test | dedicated calibration slice | by construction |
| model selection on test | walk-forward CV inside train; test touched once | `run_training` order |
| unsupervised components | anomaly ensemble, σ̂ model, drift references fit on train only | by construction |
| training/serving skew | identical transformer offline & online; batch windowing replicates streaming semantics | `test_online_offline_parity`, `test_batch_and_stream_windows_are_identical` |

## 3. Features (44 base model features + 1 auxiliary detector input + 3 anomaly)

Defined centrally in `config/features.yaml` with dtype, source, transformation, business meaning,
missing-value strategy, leakage risk, version and actionability; `FeatureRegistry.assert_matches`
fails the build if code and registry diverge. Families: current-window aggregates, lags (5 min…1 week),
rolling statistics (1 h, 3 h, 24 h, 7 d), EWM level, rate of change, volatility, OLS trend slope,
appliance switching frequency, deviation from yesterday / 7-day baseline, 24 h z-score, relative
voltage, cyclical calendar, tariff context, interactions.

## 4. Model benchmarking

`models/benchmark.py` — expanding-window walk-forward CV (4 folds) on the training period:

* classifiers: persistence rule, logistic regression, random forest, HistGradientBoosting, LightGBM,
  XGBoost, MLP;
* regressors: persistence, seasonal naive (7-day same-time baseline), ridge, random forest, LightGBM;
* metrics: PR-AUC (primary — positives ≈ 15%), ROC-AUC, Brier, ECE, F1, fit time, inference ms/row;
  MAE, RMSE, sMAPE, MASE vs persistence.

**Selection rule (practical equivalence):** among TreeSHAP-compatible models, those within 0.01 PR-AUC
of the best CV mean are treated as tied (fold-to-fold std is ≈ 0.03); ties are broken by Brier score
(a proper scoring rule). This avoids "winning" on noise and, in practice, picks the cheaper-to-serve
booster when a random forest is nominally ahead (see the research report for the latency evidence).

## 5. Champion training (`models/training.py`)

1. Anomaly ensemble fitted on train (used for alerts; anomaly features only if the ablation justifies them).
2. Champion classifier on train + **5 day-block-bootstrap members** (epistemic spread; blocks preserve intra-day dependence).
3. **Calibration** on the calibration slice; method chosen automatically (none / Platt / isotonic) by
   out-of-time log-loss *within* that slice. Decision threshold = max-F1 on calibration.
4. Regressor on train; **difficulty model σ̂(x)** fitted on cross-fitted |residuals| (contiguous time blocks).
5. **Normalised split conformal** on calibration (scores |y−ŷ|/(σ̂+ε)); **ACI** state for online use;
   **LAC conformal sets** for the classifier.
6. Global TreeSHAP importance, kNN evidence index, drift reference sample, **null-calibrated drift thresholds**
   and **Monte-Carlo-calibrated Page-Hinkley λ**.
7. Single hold-out evaluation (classification, regression, interval coverage, ACI replay with delayed
   labels, conformal sets, ensemble-error correlation, SHAP additivity, anomaly PR-AUC vs ground truth).
8. **Promotion:** saved as an immutable bundle; promoted to champion only if it beats the current champion
   on the *same* test split by ≥ 0.002 PR-AUC without worsening ECE by > 0.01 (otherwise registered as
   `rejected`). Logged to MLflow with dataset / feature / config fingerprints.

## 6. Reproducibility

`make data && make train && make research` regenerates every artifact; seeds are fixed in config;
the simulator is deterministic per (seed, day); lineage fingerprints are recorded at every step;
the bundle `metadata.json` captures versions and metrics.
