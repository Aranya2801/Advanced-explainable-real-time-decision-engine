"""Experiment 5: explainability evaluation (are the explanations *faithful* and *stable*?).

(a) Exactness: TreeSHAP additivity error.
(b) Faithfulness (deletion test): replacing the top-k |SHAP| features with training medians
    should move the model output far more than replacing k random features.
(c) Stability: Spearman correlation of |SHAP| vectors under 1% input noise; top-5 Jaccard.
(d) Global agreement: mean |SHAP| vs. permutation importance (Spearman).
(e) Counterfactual quality: achievability, required change, validity, plausibility.
(f) PDP / ICE plots for the top global features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig
from scipy.stats import spearmanr
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from decision_engine.decision.engine import DecisionPolicy
from decision_engine.explainability.counterfactual import apply_lever, lever_counterfactual
from decision_engine.features.registry import FeatureRegistry

N_ROWS = 300


def main() -> dict[str, Any]:
    ctx = load_context()
    b, s = ctx.bundle, ctx.split
    feats = b.feature_names
    ex = b.explainer
    reg = FeatureRegistry(ctx.cfg.features)
    rng = np.random.default_rng(0)
    X = s.test.sample(N_ROWS, random_state=1)
    sv = ex.shap_matrix(X)
    raw = ex.raw_output(X)
    add_err = float(np.max(np.abs(ex.base_value + sv.sum(axis=1) - raw)))
    med = s.train[feats].median()

    # (b) deletion test
    deletion = []
    for k in (1, 3, 5, 10):
        d_top, d_rand = [], []
        for i in range(len(X)):
            x = X.iloc[[i]][feats].copy()
            top = np.argsort(-np.abs(sv[i]))[:k]
            rnd = rng.choice(len(feats), size=k, replace=False)
            for idx, store in ((top, d_top), (rnd, d_rand)):
                z = x.copy()
                cols = [feats[j] for j in idx]
                z[cols] = med[cols].to_numpy()
                store.append(abs(float(ex.raw_output(pd.concat([z, X.iloc[[i]][["meter_id"]]], axis=1))[0]) - raw[i]))
        deletion.append(
            {
                "k": k,
                "mean_abs_delta_top_shap": float(np.mean(d_top)),
                "mean_abs_delta_random": float(np.mean(d_rand)),
                "ratio": float(np.mean(d_top) / max(np.mean(d_rand), 1e-9)),
            }
        )

    # (c) stability under 1% noise on stochastic features
    stoch = [f for f in feats if reg.definitions[f].source not in {"calendar", "decision_policy.tariff"}]
    std = s.train[stoch].std()
    rhos, jacc = [], []
    for i in range(100):
        x = X.iloc[[i]].copy()
        z = x.copy()
        z[stoch] = z[stoch] + rng.normal(0, 1, len(stoch)) * 0.01 * std.to_numpy()
        a, c = np.abs(ex.shap_matrix(x)[0]), np.abs(ex.shap_matrix(z)[0])
        rhos.append(spearmanr(a, c).statistic)
        ta, tc = set(np.argsort(-a)[:5]), set(np.argsort(-c)[:5])
        jacc.append(len(ta & tc) / len(ta | tc))

    # (d) SHAP vs permutation importance
    sample = s.test.sample(3000, random_state=2)
    perm = permutation_importance(
        b.classifier,
        sample[feats],
        sample["y_peak"],
        scoring="average_precision",
        n_repeats=3,
        random_state=0,
        n_jobs=1,
    )
    gi = b.global_importance.set_index("feature")["mean_abs_shap"].reindex(feats)
    rho_global = float(spearmanr(gi.to_numpy(), perm.importances_mean).statistic)
    top15 = b.global_importance.head(15)

    # (e) counterfactual quality on high-risk test windows
    policy = DecisionPolicy(ctx.cfg.policy)
    p_test = b.predict_proba(s.test)
    hi_risk = s.test[p_test >= b.decision_threshold].sample(
        min(200, int((p_test >= b.decision_threshold).sum())), random_state=3
    )
    cf_rows = []
    for _, r in hi_risk.iterrows():
        x = r.to_frame().T.infer_objects()
        for lname, lever in policy.spec["counterfactual"]["levers"].items():
            cf = lever_counterfactual(b.predict_proba, x, lname, lever, b.decision_threshold)
            plausible = None
            if cf.achievable and cf.required_change_pct is not None:
                z = apply_lever(x, lever, cf.required_change_pct / 100, -1.0)
                valid = bool(b.predict_proba(z)[0] < b.decision_threshold)
                plausible = bool(
                    all(
                        b.feature_bounds[c][0] <= float(z[c].iloc[0]) <= b.feature_bounds[c][1]
                        for c in [*lever["features"], *lever.get("coupled_features", [])]
                        if c in b.feature_bounds and pd.notna(z[c].iloc[0])
                    )
                )
            else:
                valid = None
            cf_rows.append(
                {
                    "lever": lname,
                    "achievable": cf.achievable,
                    "required_change_pct": cf.required_change_pct,
                    "valid": valid,
                    "within_training_envelope": plausible,
                }
            )
    cf_df = pd.DataFrame(cf_rows)
    cf_sum = (
        cf_df.groupby("lever")
        .agg(
            n=("achievable", "size"),
            achievable_rate=("achievable", "mean"),
            median_required_change_pct=("required_change_pct", "median"),
            validity_rate=("valid", lambda v: float(pd.Series(v).dropna().astype(bool).mean())),
            plausibility_rate=("within_training_envelope", lambda v: float(pd.Series(v).dropna().astype(bool).mean())),
        )
        .reset_index()
    )

    # figures
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    t = top15.iloc[::-1]
    ax.barh(t["feature"], t["mean_abs_shap"], color=PALETTE[0])
    ax.set_xlabel(f"mean |SHAP| ({ex.output_space})")
    ax.set_title("Global feature importance (TreeSHAP, test)")
    savefig(fig, "global_shap_importance")

    fig, ax = plt.subplots(figsize=(5, 3.4))
    dd = pd.DataFrame(deletion)
    ax.plot(dd["k"], dd["mean_abs_delta_top_shap"], "o-", label="top-k |SHAP| features removed")
    ax.plot(dd["k"], dd["mean_abs_delta_random"], "s--", label="k random features removed")
    ax.set_xlabel("k")
    ax.set_ylabel(f"mean |Δ output| ({ex.output_space})")
    ax.set_title("Faithfulness: deletion test")
    ax.legend(fontsize=8)
    savefig(fig, "shap_deletion_test")

    top3 = top15["feature"].head(3).tolist()
    pdp_X = s.test[feats].sample(600, random_state=4)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    PartialDependenceDisplay.from_estimator(
        b.classifier,
        pdp_X,
        top3,
        kind="both",
        subsample=60,
        random_state=0,
        ax=axes,
        ice_lines_kw={"alpha": 0.15},
        pd_line_kw={"color": PALETTE[1], "lw": 2.5},
    )
    fig.suptitle("Partial dependence (orange) + ICE curves for top-3 features")
    savefig(fig, "pdp_ice_top3")

    # local example waterfall-like bar for one high-risk window
    xr = hi_risk.iloc[[0]]
    le = ex.explain_row(xr)
    top = le.top(10)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(
        [f"{k} = {float(xr[k].iloc[0]):.3g}" for k, _ in top],
        [v for _, v in top],
        color=[PALETTE[4] if v > 0 else PALETTE[2] for _, v in top],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"SHAP contribution ({ex.output_space}); base={le.base_value:.2f}, f(x)={le.raw_output:.2f}")
    ax.set_title("Local explanation of one high-risk decision")
    savefig(fig, "local_explanation_example")

    out = {
        "additivity_max_error": add_err,
        "output_space": ex.output_space,
        "deletion_test": deletion,
        "stability_spearman_mean": float(np.nanmean(rhos)),
        "stability_top5_jaccard_mean": float(np.mean(jacc)),
        "shap_vs_permutation_spearman": rho_global,
        "permutation_top10": pd.Series(perm.importances_mean, index=feats)
        .sort_values(ascending=False)
        .head(10)
        .to_dict(),
        "shap_top10": top15.head(10).set_index("feature")["mean_abs_shap"].to_dict(),
        "counterfactuals": cf_sum.to_dict("records"),
    }
    save_json("explainability", out)
    print({k: v for k, v in out.items() if k not in ("permutation_top10", "shap_top10")})
    return out


if __name__ == "__main__":
    main()
