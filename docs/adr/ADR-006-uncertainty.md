# ADR-006: Uncertainty — calibration + normalised adaptive conformal + conformal sets + bootstrap ensemble

**Status:** accepted

## Context
Time series violate exchangeability; drift is expected (new appliances, tariff/grid changes).

## Decision
Calibrate probabilities (method auto-selected out-of-time); intervals via split conformal normalised by a learned difficulty
model and wrapped in **Adaptive Conformal Inference** online; LAC conformal sets for the classifier; day-block bootstrap
ensemble for epistemic spread.

## Alternatives
Quantile regression only (no coverage guarantee); Bayesian models / MC dropout (heavier, calibration not guaranteed);
static split conformal (under-covers after drift — shown in research §6).

## Consequences
+ Distribution-free marginal guarantees under exchangeability, long-run coverage under shift. − ACI needs delayed labels; between
shift and label arrival coverage can dip (bounded by the 60-min horizon).
