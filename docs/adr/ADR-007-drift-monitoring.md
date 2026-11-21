# ADR-007: Drift monitoring — null-calibrated thresholds, importance weighting, calibration-residual Page-Hinkley

**Status:** accepted

## Context
Textbook PSI thresholds raised alarms on every in-distribution day because features are autocorrelated; Page-Hinkley on raw
squared error alarmed continuously because the loss level has no known null.

## Decision
Per-feature PSI thresholds from contiguous in-distribution blocks (99th pct); overall status weighted by SHAP importance share;
concept drift via Page-Hinkley on `(p−y)² − p(1−p)` with known null mean 0 and Monte-Carlo-calibrated λ.

## Alternatives
Fixed thresholds (unusable here); ADWIN/DDM on error rates (need a reference error level); classifier two-sample tests (stronger but
costlier, future work); MMD (heavier).

## Consequences
+ Near-zero false alarms with same-day detection of the injected shift. − Thresholds are tied to the live-window size; recalibrate
if `drift_window` changes (done automatically at training time).
