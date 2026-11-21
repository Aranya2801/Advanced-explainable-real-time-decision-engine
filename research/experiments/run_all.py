"""Run every research experiment and regenerate research/reports/RESEARCH_REPORT.md.

python research/experiments/run_all.py
"""

from __future__ import annotations

import time

import exp_anomaly
import exp_drift
import exp_explainability
import exp_models_ablation
import exp_policy_optimization
import exp_robustness
import exp_uncertainty
import report

EXPERIMENTS = [
    ("models_ablation", exp_models_ablation.main),
    ("policy_optimization", exp_policy_optimization.main),
    ("uncertainty", exp_uncertainty.main),
    ("explainability", exp_explainability.main),
    ("drift", exp_drift.main),
    ("robustness", exp_robustness.main),
    ("anomaly", exp_anomaly.main),
]


def main() -> None:
    for name, fn in EXPERIMENTS:
        t = time.time()
        print(f"\n=== {name} ===")
        fn()
        print(f"--- {name} done in {time.time() - t:.1f}s")
    report.main()


if __name__ == "__main__":
    main()
