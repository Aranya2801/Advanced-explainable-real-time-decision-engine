# ADR-003: Model selection — evidence-based, with practical equivalence and serving cost

**Status:** accepted

## Context
Seven classifiers were benchmarked with walk-forward CV (results in `research/results/`). The top tree ensembles
differ by less than the fold-to-fold standard deviation of PR-AUC; their serving cost differs by an order of magnitude
once exact TreeSHAP and counterfactual search run on every decision.

## Decision
Select among TreeSHAP-compatible models by PR-AUC; treat models within **0.01 PR-AUC** of the best as tied and break
ties by **Brier score**. Deep models (LSTM/TCN/Transformer) are not included in the champion pool: the MLP baseline on the
same engineered lag features underperformed trees, and sequence models would add serving cost and lose exact attribution
without evidence of benefit. The benchmark harness accepts new learners if evidence changes.

## Alternatives
Pick the raw best mean (overfits noise; chose a 10× slower random forest); multi-objective optimisation including latency
(more principled; future work); AutoML (less transparent).

## Consequences
+ Robust to selection noise; low-latency explanations. − On a given hold-out draw the tied random forest may score slightly
higher; this is reported transparently in the research report with CIs.
