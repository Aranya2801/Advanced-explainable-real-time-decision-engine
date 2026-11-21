"""Experiment 7: robustness to data pathologies (3 seeds each).

* random missingness of stochastic features (MCAR) at 10/30/50%
* multiplicative Gaussian noise on load features at 5/10/20%
* extreme-value injection: are outputs still valid, and does the anomaly ensemble flag them?
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig

from decision_engine.features.registry import FeatureRegistry
from decision_engine.models.metrics import classification_metrics

SEEDS = (0, 1, 2)


def main() -> dict[str, Any]:
    ctx = load_context()
    b, s = ctx.bundle, ctx.split
    reg = FeatureRegistry(ctx.cfg.features)
    stoch = [f for f in b.feature_names if reg.definitions[f].source not in {"calendar", "decision_policy.tariff"}]
    load_feats = [f for f in b.feature_names if f.startswith("power_") or f in ("unmetered_kw", "intensity_mean")]
    y = s.test["y_peak"].to_numpy()
    base = classification_metrics(y, b.predict_proba(s.test))
    rows = [{"perturbation": "none", "level": 0.0, "pr_auc": base["pr_auc"], "pr_auc_std": 0.0, "brier": base["brier"]}]

    for rate in (0.1, 0.3, 0.5):
        res = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            X = s.test.copy()
            mask = rng.random((len(X), len(stoch))) < rate
            vals = np.array(X[stoch].to_numpy(dtype=float), copy=True)
            vals[mask] = np.nan
            X[stoch] = vals
            res.append(classification_metrics(y, b.predict_proba(X)))
        rows.append(
            {
                "perturbation": "missing_mcar",
                "level": rate,
                "pr_auc": np.mean([r["pr_auc"] for r in res]),
                "pr_auc_std": np.std([r["pr_auc"] for r in res]),
                "brier": np.mean([r["brier"] for r in res]),
            }
        )
    for sigma in (0.05, 0.1, 0.2):
        res = []
        for sd in SEEDS:
            rng = np.random.default_rng(100 + sd)
            X = s.test.copy()
            X[load_feats] = X[load_feats] * (1 + rng.normal(0, sigma, (len(X), len(load_feats))))
            res.append(classification_metrics(y, b.predict_proba(X)))
        rows.append(
            {
                "perturbation": "gaussian_noise",
                "level": sigma,
                "pr_auc": np.mean([r["pr_auc"] for r in res]),
                "pr_auc_std": np.std([r["pr_auc"] for r in res]),
                "brier": np.mean([r["brier"] for r in res]),
            }
        )
    df = pd.DataFrame(rows)

    # extreme values: x50 on current-window load for 1% of rows
    rng = np.random.default_rng(7)
    X = s.test.copy()
    idx = rng.choice(len(X), size=max(1, len(X) // 100), replace=False)
    for c in ("power_mean", "power_max", "intensity_mean", "unmetered_kw"):
        X.iloc[idx, X.columns.get_loc(c)] = X.iloc[idx][c].to_numpy() * 50
    pr = b.predict(X)
    an = b.anomaly.score(X)["anomaly_score"].to_numpy()
    thr = ctx.cfg.core["alerting"]["anomaly_alert"]
    extreme = {
        "n_injected": len(idx),
        "outputs_finite": bool(np.isfinite(pr["p"]).all() and np.isfinite(pr["forecast"]).all()),
        "probabilities_in_unit_interval": bool(((pr["p"] >= 0) & (pr["p"] <= 1)).all()),
        "anomaly_flag_rate_on_injected": float((an[idx] >= thr).mean()),
        "anomaly_flag_rate_on_clean": float(np.delete(an >= thr, idx).mean()),
        "mean_interval_width_injected": float((pr["hi"] - pr["lo"])[idx].mean()),
        "mean_interval_width_clean": float(np.delete(pr["hi"] - pr["lo"], idx).mean()),
    }

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, (name, g) in enumerate(df[df["perturbation"] != "none"].groupby("perturbation")):
        ax.errorbar(g["level"], g["pr_auc"], yerr=g["pr_auc_std"], fmt="o-", color=PALETTE[i], label=name, capsize=3)
    ax.axhline(base["pr_auc"], color="black", ls="--", lw=1, label="clean")
    ax.set_xlabel("perturbation level (missing rate / relative noise σ)")
    ax.set_ylabel("PR-AUC (test)")
    ax.set_title("Robustness to missing data and noise")
    ax.legend(fontsize=8)
    savefig(fig, "robustness")
    out = {"perturbations": df.to_dict("records"), "extreme_values": extreme}
    save_json("robustness", out)
    print(df.round(4).to_string(index=False))
    print(extreme)
    return out


if __name__ == "__main__":
    main()
