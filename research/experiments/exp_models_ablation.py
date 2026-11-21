"""Experiment 1+2: model comparison on the hold-out + component ablation study.

Ablation ladder (all trained on train, calibrated on calibration, scored once on test):

    A  Baseline            logistic regression on raw window aggregates + calendar
    B  Feature Engineering logistic regression on the engineered feature set
    C  Advanced Model      champion learner on engineered features (uncalibrated)
    D  + Anomaly Features  champion learner on engineered + anomaly-ensemble features
    E  + Decision Engine   C's probabilities -> expected-cost decision engine (vs. naive threshold)
    F  Full System         calibrated probs + conformal + guardrails (anomaly / DQ / budget)

A-D are scored on prediction metrics; E-F on *realised decision cost* against the actual
outcomes, which is what the system is ultimately for.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, day_blocks_bootstrap, load_context, plt, save_json, savefig
from sklearn.metrics import average_precision_score

from decision_engine.decision.engine import DecisionContext, DecisionEngine, DecisionPolicy
from decision_engine.features.registry import FeatureRegistry
from decision_engine.models.metrics import classification_metrics
from decision_engine.models.training import select_calibration
from decision_engine.models.zoo import make_classifier
from decision_engine.schemas import Action
from decision_engine.uncertainty.calibration import ProbabilityCalibrator

SEEDS = (11, 22, 33)


def fit_eval(name: str, feats: list[str], ctx: Any, seed: int) -> dict[str, Any]:
    s = ctx.split
    m = make_classifier(name, ctx.cfg.model, seed, peak_threshold=s.peak_threshold_kw)
    t = time.perf_counter()
    m.fit(s.train[feats], s.train["y_peak"])
    fit_s = time.perf_counter() - t
    p_raw = m.predict_proba(s.test[feats])[:, 1]
    raw_c = m.predict_proba(s.calibration[feats])[:, 1]
    method = select_calibration(raw_c, s.calibration)  # same protocol as the champion
    cal = ProbabilityCalibrator(method).fit(raw_c, s.calibration["y_peak"])
    p_cal = cal.transform(p_raw)
    y = s.test["y_peak"].to_numpy()
    return {
        "model": m,
        "p_raw": p_raw,
        "p_cal": p_cal,
        "fit_s": fit_s,
        "raw": classification_metrics(y, p_raw),
        "cal": classification_metrics(y, p_cal),
    }


def realised_cost(
    policy: DecisionPolicy, actions: list[Action], test: pd.DataFrame, thr: float, in_peak: np.ndarray
) -> dict[str, float]:
    t = policy.tariff
    y = test["y_future_kw"].to_numpy()
    excess = np.clip(y - thr, 0, None)
    price = np.where(in_peak, t["peak_price_per_kwh"], t["offpeak_price_per_kwh"])
    c_peak = excess * (price + t["demand_charge_per_kw"])
    inc = np.array([policy.action(a)["inconvenience_cost"] for a in actions])
    red = np.array([policy.action(a)["peak_reduction"] for a in actions])
    cost = inc + c_peak * (1 - red)
    disruptive = np.array([a == Action.REDUCE_LOAD_NOW for a in actions])
    abstain = np.array([a in (Action.HOLD_FOR_REVIEW, Action.INVESTIGATE_ANOMALY) for a in actions])
    return {
        "total_cost": float(cost.sum()),
        "mean_cost": float(cost.mean()),
        "disruptive_actions": int(disruptive.sum()),
        "abstain_or_investigate": int(abstain.sum()),
        "action_rate": float(np.mean([a in (Action.SHIFT_FLEXIBLE_LOAD, Action.REDUCE_LOAD_NOW) for a in actions])),
    }


def engine_actions(
    policy: DecisionPolicy,
    test: pd.DataFrame,
    p: np.ndarray,
    pred: dict[str, np.ndarray],
    anomaly: np.ndarray,
    bundle: Any,
    in_near_peak: np.ndarray,
    guardrails: bool,
    rule_overrides: dict[str, Any] | None = None,
) -> list[Action]:
    spec = dict(policy.spec)
    if rule_overrides:
        spec = {**spec, "rules": {**spec["rules"], **rule_overrides}}
    if not guardrails:
        spec = {
            **spec,
            "rules": {
                **spec["rules"],
                "abstain_on_data_quality_failure": False,
                "anomaly_investigate_percentile": 2.0,
                "max_disruptive_actions_per_day": 10**9,
                "min_confidence_for_disruptive_action": 0.0,
            },
        }
    eng = DecisionEngine(DecisionPolicy(spec))
    order = np.argsort(test["window_start"].to_numpy(), kind="stable")
    acts: list[Action] = [Action.NO_ACTION] * len(test)
    recs = test[["meter_id", "window_start", "completeness"]].to_dict("records")
    sets = [bundle.conformal_cls.predict_set(float(x)) for x in p]
    for i in order:
        r = recs[i]
        ctx = DecisionContext(
            meter_id=r["meter_id"],
            day=r["window_start"].date(),
            peak_probability=float(p[i]),
            forecast_kw=float(pred["forecast"][i]),
            interval_low_kw=float(pred["lo"][i]),
            interval_high_kw=float(pred["hi"][i]),
            peak_threshold_kw=bundle.peak_threshold_kw,
            conformal_set=sets[i],
            ensemble_std=float(pred["ensemble_std"][i]),
            anomaly_score=float(anomaly[i]),
            anomaly_top_detector=None,
            completeness=float(r["completeness"]),
            dq_status="OK",
            drift_status="OK",
            in_or_near_peak=bool(in_near_peak[i]),
            decision_threshold=bundle.decision_threshold,
        )
        acts[i] = eng.decide(ctx).action
    return acts


def main() -> dict[str, Any]:
    ctx = load_context()
    reg = FeatureRegistry(ctx.cfg.features)
    s, b = ctx.split, ctx.bundle
    y = s.test["y_peak"].to_numpy()
    base = reg.names(("base",))
    raw = reg.ablation_sets["raw"]
    champ = b.classifier_name

    # ---------------- model leaderboard on hold-out (transparency; selection used walk-forward only)
    board = []
    for name in [
        "persistence_rule",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "lightgbm",
        "xgboost",
        "mlp",
    ]:
        r = fit_eval(name, base, ctx, SEEDS[0])
        lo, hi = day_blocks_bootstrap(lambda idx, pc=r["p_cal"]: average_precision_score(y[idx], pc[idx]), s.test)
        board.append(
            {
                "model": name,
                "pr_auc": r["cal"]["pr_auc"],
                "pr_auc_ci95": [lo, hi],
                "roc_auc": r["cal"]["roc_auc"],
                "brier": r["cal"]["brier"],
                "ece": r["cal"]["ece"],
                "f1": r["cal"]["f1"],
                "fit_s": r["fit_s"],
            }
        )
    board_df = pd.DataFrame(board).sort_values("pr_auc", ascending=False)

    # ---------------- ablation A-D (3 seeds where stochastic)
    rows = []
    for label, name, feats in [
        ("A Baseline (LR, raw)", "logistic_regression", raw),
        ("B Feature Eng. (LR, engineered)", "logistic_regression", base),
        ("B2 B + collinear voltage_dev_24h", "logistic_regression", base + reg.names(("auxiliary",))),
        (f"C Advanced ({champ}, engineered)", champ, base),
        ("D C + anomaly features", champ, reg.names(("base", "anomaly"))),
    ]:
        seeds = SEEDS if name != "logistic_regression" else SEEDS[:1]
        res = [fit_eval(name, feats, ctx, sd) for sd in seeds]
        rows.append(
            {
                "stage": label,
                "n_features": len(feats),
                "seeds": len(seeds),
                **{
                    f"{k}_mean": float(np.mean([r["raw"][k] for r in res]))
                    for k in ("pr_auc", "roc_auc", "brier", "ece")
                },
                **{f"{k}_std": float(np.std([r["raw"][k] for r in res])) for k in ("pr_auc", "brier")},
                "cal_brier_mean": float(np.mean([r["cal"]["brier"] for r in res])),
                "cal_ece_mean": float(np.mean([r["cal"]["ece"] for r in res])),
            }
        )
    abl = pd.DataFrame(rows)

    # ---------------- decision-level evaluation E-F (realised cost on actual outcomes)
    policy = DecisionPolicy(ctx.cfg.policy)
    pred = b.predict(s.test)
    an = b.anomaly.score(s.test)["anomaly_score"].to_numpy()
    hours = s.test["window_start"].dt.tz_convert(policy.tariff.get("timezone", "UTC")).dt.hour.to_numpy()
    ph = set(policy.tariff["peak_hours"])
    in_peak = np.isin(hours, list(ph))
    near = in_peak | np.isin((hours + 1) % 24, list(ph))
    thr = b.peak_threshold_kw
    pol: dict[str, list[Action]] = {
        "never_act": [Action.NO_ACTION] * len(y),
        "always_shift": [Action.SHIFT_FLEXIBLE_LOAD] * len(y),
        "always_reduce": [Action.REDUCE_LOAD_NOW] * len(y),
        "naive_threshold_raw_p>=0.5_reduce": [
            Action.REDUCE_LOAD_NOW if p >= 0.5 else Action.NO_ACTION for p in pred["p_raw"]
        ],
        "E engine_uncalibrated_no_guardrails": engine_actions(policy, s.test, pred["p_raw"], pred, an, b, near, False),
        "engine_calibrated_no_guardrails": engine_actions(policy, s.test, pred["p"], pred, an, b, near, False),
        "F full_system (calibrated + guardrails)": engine_actions(policy, s.test, pred["p"], pred, an, b, near, True),
    }
    # oracle: perfect foresight of the outcome, same cost model
    t = policy.tariff
    excess = np.clip(s.test["y_future_kw"].to_numpy() - thr, 0, None)
    c_peak = excess * (
        np.where(in_peak, t["peak_price_per_kwh"], t["offpeak_price_per_kwh"]) + t["demand_charge_per_kw"]
    )
    acts = [Action.NO_ACTION, Action.SHIFT_FLEXIBLE_LOAD, Action.REDUCE_LOAD_NOW]
    costs = np.column_stack(
        [policy.action(a)["inconvenience_cost"] + c_peak * (1 - policy.action(a)["peak_reduction"]) for a in acts]
    )
    pol["oracle (perfect foresight)"] = [acts[j] for j in costs.argmin(axis=1)]
    dec = []
    base_cost = None
    for name, a in pol.items():
        r = realised_cost(policy, a, s.test, thr, in_peak)
        if name == "never_act":
            base_cost = r["total_cost"]
        dec.append({"policy": name, **r})
    dec_df = pd.DataFrame(dec)
    assert base_cost is not None
    oracle_sav = base_cost - float(dec_df.loc[dec_df["policy"].str.startswith("oracle"), "total_cost"].iloc[0])
    dec_df["savings_vs_never_act"] = base_cost - dec_df["total_cost"]
    dec_df["pct_of_oracle_savings"] = 100 * dec_df["savings_vs_never_act"] / oracle_sav

    # ---------------- figures
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bd = board_df.iloc[::-1]
    err = np.array([[r["pr_auc"] - r["pr_auc_ci95"][0], r["pr_auc_ci95"][1] - r["pr_auc"]] for _, r in bd.iterrows()]).T
    ax.barh(bd["model"], bd["pr_auc"], xerr=err, color=[PALETTE[0] if m == champ else PALETTE[5] for m in bd["model"]])
    ax.set_xlabel("PR-AUC on hold-out (calibrated), 95% day-block bootstrap CI")
    ax.set_title("Model comparison (champion highlighted)")
    savefig(fig, "model_comparison")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(range(len(abl)), abl["pr_auc_mean"], yerr=abl["pr_auc_std"], color=PALETTE[: len(abl)])
    ax.set_xticks(range(len(abl)), [s.split(" ")[0] for s in abl["stage"]], rotation=0)
    ax.set_ylabel("PR-AUC (test)")
    ax.set_ylim(0, 1)
    ax.set_title("Ablation: prediction quality")
    for i, v in enumerate(abl["pr_auc_mean"]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    savefig(fig, "ablation_prediction")

    fig, ax = plt.subplots(figsize=(8, 4))
    dd = dec_df.sort_values("savings_vs_never_act")
    ax.barh(
        dd["policy"],
        dd["savings_vs_never_act"],
        color=[PALETTE[2] if v > 0 else PALETTE[4] for v in dd["savings_vs_never_act"]],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"Realised savings vs. never acting ({policy.tariff['currency']}, test period)")
    ax.set_title("Decision-level ablation: value of the decision engine")
    savefig(fig, "ablation_decision_value")

    out = {
        "leaderboard_holdout": board_df.to_dict("records"),
        "ablation_prediction": abl.to_dict("records"),
        "ablation_decision": dec_df.to_dict("records"),
        "champion": champ,
        "note": "Leaderboard is for transparency only; the champion was selected on walk-forward CV within "
        "the training period (never on test).",
    }
    save_json("ablation_and_models", out)
    board_df.to_csv(ctx.cfg.path("results_dir") / "leaderboard_holdout.csv", index=False)
    abl.to_csv(ctx.cfg.path("results_dir") / "ablation_prediction.csv", index=False)
    dec_df.to_csv(ctx.cfg.path("results_dir") / "ablation_decision.csv", index=False)
    print(board_df[["model", "pr_auc", "brier", "ece"]].round(4).to_string(index=False))
    print(abl[["stage", "pr_auc_mean", "pr_auc_std", "brier_mean", "cal_ece_mean"]].round(4).to_string(index=False))
    print(
        dec_df[["policy", "total_cost", "savings_vs_never_act", "pct_of_oracle_savings", "disruptive_actions"]]
        .round(2)
        .to_string(index=False)
    )
    return out


if __name__ == "__main__":
    main()
