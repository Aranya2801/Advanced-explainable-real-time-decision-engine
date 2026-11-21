"""Experiment 3: guardrail decomposition + policy optimisation (Pareto frontier).

Guardrails exist for safety/comfort, not cost — so instead of tuning them to maximise
savings (which would just switch them off), we trace the **Pareto frontier** of
(realised savings, disruptive actions, human-review load) over a grid of guardrail
parameters on the *calibration* period, pick the knee policy there, and report its
performance once on the *test* period.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig
from exp_models_ablation import engine_actions, realised_cost

from decision_engine.decision.engine import DecisionPolicy
from decision_engine.schemas import Action


def _inputs(ctx: Any, df: pd.DataFrame, policy: DecisionPolicy) -> tuple[Any, ...]:
    b = ctx.bundle
    pred = b.predict(df)
    an = b.anomaly.score(df)["anomaly_score"].to_numpy()
    hours = df["window_start"].dt.tz_convert(policy.tariff.get("timezone", "UTC")).dt.hour.to_numpy()
    ph = list(policy.tariff["peak_hours"])
    in_peak = np.isin(hours, ph)
    near = in_peak | np.isin((hours + 1) % 24, ph)
    return pred, an, in_peak, near


def evaluate(
    ctx: Any, df: pd.DataFrame, policy: DecisionPolicy, overrides: dict[str, Any], inputs: tuple[Any, ...]
) -> dict[str, Any]:
    pred, an, in_peak, near = inputs
    acts = engine_actions(policy, df, pred["p"], pred, an, ctx.bundle, near, True, overrides)
    never = realised_cost(policy, [Action.NO_ACTION] * len(df), df, ctx.bundle.peak_threshold_kw, in_peak)
    r = realised_cost(policy, acts, df, ctx.bundle.peak_threshold_kw, in_peak)
    r["savings"] = never["total_cost"] - r["total_cost"]
    return r


def pareto(df: pd.DataFrame) -> pd.Series:
    """Non-dominated: maximise savings, minimise disruptive actions and review load."""
    keep = []
    for _, r in df.iterrows():
        dominated = (
            (df["savings"] >= r["savings"])
            & (df["disruptive_actions"] <= r["disruptive_actions"])
            & (df["abstain_or_investigate"] <= r["abstain_or_investigate"])
            & (
                (df["savings"] > r["savings"])
                | (df["disruptive_actions"] < r["disruptive_actions"])
                | (df["abstain_or_investigate"] < r["abstain_or_investigate"])
            )
        ).any()
        keep.append(not dominated)
    return pd.Series(keep, index=df.index)


def main() -> dict[str, Any]:
    ctx = load_context()
    policy = DecisionPolicy(ctx.cfg.policy)
    cal, test = ctx.split.calibration, ctx.split.test
    in_cal, in_test = _inputs(ctx, cal, policy), _inputs(ctx, test, policy)
    default = {
        k: policy.rules[k]
        for k in (
            "min_confidence_for_disruptive_action",
            "anomaly_investigate_percentile",
            "max_disruptive_actions_per_day",
        )
    }

    # guardrail decomposition on test (one guardrail relaxed at a time)
    off = {
        "min_confidence_for_disruptive_action": 0.0,
        "anomaly_investigate_percentile": 2.0,
        "max_disruptive_actions_per_day": 10**9,
    }
    decomp = []
    for name, ov in [
        ("all guardrails (default)", {}),
        ("without low-confidence downgrade", {"min_confidence_for_disruptive_action": 0.0}),
        ("without anomaly investigation", {"anomaly_investigate_percentile": 2.0}),
        ("without comfort budget", {"max_disruptive_actions_per_day": 10**9}),
        ("no guardrails", off),
    ]:
        decomp.append({"variant": name, **evaluate(ctx, test, policy, ov, in_test)})
    decomp_df = pd.DataFrame(decomp)

    # grid on calibration period
    grid = list(itertools.product([0.0, 0.05, 0.1, 0.2, 0.3], [0.98, 0.99, 0.995, 2.0], [3, 6, 12, 10**9]))
    rows = []
    for mc, ap, bud in grid:
        ov = {
            "min_confidence_for_disruptive_action": mc,
            "anomaly_investigate_percentile": ap,
            "max_disruptive_actions_per_day": bud,
        }
        rows.append({**ov, **evaluate(ctx, cal, policy, ov, in_cal)})
    g = pd.DataFrame(rows)
    g["pareto"] = pareto(g)
    front = g[g["pareto"]].copy()
    # knee: max savings per disruptive action among frontier points capturing >=75% of max frontier savings
    target = 0.75 * front["savings"].max()
    cand = front[front["savings"] >= target].copy()
    cand["review_load"] = cand["abstain_or_investigate"]
    knee = cand.sort_values(["disruptive_actions", "review_load", "savings"], ascending=[True, True, False]).iloc[0]
    chosen = {k: (int(knee[k]) if k == "max_disruptive_actions_per_day" else float(knee[k])) for k in default}
    test_default = evaluate(ctx, test, policy, {}, in_test)
    test_chosen = evaluate(ctx, test, policy, chosen, in_test)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(g["disruptive_actions"], g["savings"], s=14, color=PALETTE[5], alpha=0.5, label="grid policies")
    f = front.sort_values("disruptive_actions")
    ax.plot(f["disruptive_actions"], f["savings"], "o-", color=PALETTE[0], label="Pareto frontier")
    ax.scatter(
        [knee["disruptive_actions"]],
        [knee["savings"]],
        s=120,
        marker="*",
        color=PALETTE[1],
        zorder=5,
        label="selected (knee)",
    )
    d0 = evaluate(ctx, cal, policy, {}, in_cal)
    ax.scatter(
        [d0["disruptive_actions"]],
        [d0["savings"]],
        s=80,
        marker="X",
        color=PALETTE[4],
        zorder=5,
        label="default policy",
    )
    ax.set_xlabel("disruptive actions (REDUCE_LOAD_NOW), calibration period")
    ax.set_ylabel("realised savings vs. never acting")
    ax.set_title("Guardrail policy optimisation — Pareto frontier")
    ax.legend(fontsize=8)
    savefig(fig, "policy_pareto")

    out = {
        "guardrail_decomposition_test": decomp_df.to_dict("records"),
        "grid_calibration": g.to_dict("records"),
        "default_rules": default,
        "selected_rules": chosen,
        "test_default": test_default,
        "test_selected": test_chosen,
    }
    save_json("policy_optimization", out)
    print(
        decomp_df[["variant", "savings", "disruptive_actions", "abstain_or_investigate"]]
        .round(2)
        .to_string(index=False)
    )
    print(
        "selected",
        chosen,
        "\ntest default",
        {k: round(v, 2) for k, v in test_default.items()},
        "\ntest selected",
        {k: round(v, 2) for k, v in test_chosen.items()},
    )
    return out


if __name__ == "__main__":
    main()
