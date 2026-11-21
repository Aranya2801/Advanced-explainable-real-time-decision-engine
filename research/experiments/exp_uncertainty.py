"""Experiment 4: uncertainty quantification.

(a) Calibration methods (none / Platt / isotonic): ECE, Brier, PR-AUC trade-off.
(b) Conformal intervals: unnormalised vs. normalised (learned σ̂) split conformal vs. ACI —
    marginal coverage, width, interval score, and **coverage over time** under drift.
(c) Epistemic signal: does bootstrap-ensemble std rank errors (Spearman, risk-coverage curve)?
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig

from decision_engine.models.metrics import classification_metrics, interval_metrics, reliability_curve
from decision_engine.uncertainty.calibration import ProbabilityCalibrator
from decision_engine.uncertainty.conformal import AdaptiveConformal, SplitConformalRegressor


def aci_replay(
    base: SplitConformalRegressor,
    scores: np.ndarray,
    test: pd.DataFrame,
    yhat: np.ndarray,
    sigma: np.ndarray,
    alpha: float,
    gamma: float,
    delay: int,
) -> tuple[np.ndarray, np.ndarray]:
    aci = AdaptiveConformal(base, scores, target_alpha=alpha, gamma=gamma)
    y = test["y_future_kw"].to_numpy()
    order = np.argsort(test["window_start"].to_numpy(), kind="stable")
    lo, hi = np.zeros(len(y)), np.zeros(len(y))
    pend: list[int] = []
    for j, i in enumerate(order):
        lo[i], hi[i] = aci.interval(float(yhat[i]), float(sigma[i]) if base.normalised else None)
        pend.append(i)
        if j >= delay:
            k = pend.pop(0)
            aci.update(float(y[k]), float(yhat[k]), float(sigma[k]) if base.normalised else None, lo[k], hi[k])
    return lo, hi


def main() -> dict[str, Any]:
    ctx = load_context()
    b, s, cfg = ctx.bundle, ctx.split, ctx.cfg
    feats = b.feature_names
    y = s.test["y_peak"].to_numpy()

    # (a) calibration study
    raw_cal = b.classifier.predict_proba(s.calibration[feats])[:, 1]
    raw_test = b.classifier.predict_proba(s.test[feats])[:, 1]
    cal_rows, curves = [], {}
    for m in ("none", "sigmoid", "isotonic"):
        c = ProbabilityCalibrator(m).fit(raw_cal, s.calibration["y_peak"].to_numpy())
        p = c.transform(raw_test)
        mm = classification_metrics(y, p)
        cal_rows.append({"method": m, **{k: mm[k] for k in ("ece", "brier", "log_loss", "pr_auc", "roc_auc")}})
        curves[m] = reliability_curve(y, p, 12)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    for i, (m, c) in enumerate(curves.items()):
        ax.plot(c["confidence"], c["accuracy"], "o-", color=PALETTE[i], label=m, ms=4)
    ax.set_xlabel("predicted P(peak)")
    ax.set_ylabel("observed frequency")
    ax.set_title("Reliability diagram (test)")
    ax.legend()
    savefig(fig, "reliability_diagram")

    # (b) conformal study
    alpha = b.conformal_reg.alpha
    gamma = float(cfg.model["conformal"]["aci_gamma"])
    yreg = s.test["y_future_kw"].to_numpy()
    yhat_cal = np.clip(b.regressor.predict(s.calibration[feats]), 0, None)
    yhat = np.clip(b.regressor.predict(s.test[feats]), 0, None)
    sig = b.sigma(s.test)
    delay = cfg.horizon * s.test["meter_id"].nunique()
    variants = {}
    unnorm = SplitConformalRegressor(alpha, normalised=False).fit(s.calibration["y_future_kw"].to_numpy(), yhat_cal)
    variants["split_unnormalised"] = unnorm.interval(yhat)
    norm = b.conformal_reg
    variants["split_normalised"] = norm.interval(yhat, sig)
    sc_un = np.abs(s.calibration["y_future_kw"].to_numpy() - yhat_cal)
    variants["aci_unnormalised"] = aci_replay(unnorm, sc_un, s.test, yhat, sig, alpha, gamma, delay)
    variants["aci_normalised"] = aci_replay(norm, b.calibration_scores, s.test, yhat, sig, alpha, gamma, delay)
    conf_rows = [{"method": k, **interval_metrics(yreg, lo, hi, alpha)} for k, (lo, hi) in variants.items()]
    day = s.test["window_start"].dt.floor("D")
    daily = pd.DataFrame(
        {
            k: pd.Series(((yreg >= lo) & (yreg <= hi)).astype(float)).groupby(day.to_numpy()).mean()
            for k, (lo, hi) in variants.items()
        }
    )
    by_meter = {
        k: pd.Series(((yreg >= lo) & (yreg <= hi)).astype(float))
        .groupby(s.test["meter_id"].to_numpy())
        .mean()
        .to_dict()
        for k, (lo, hi) in variants.items()
    }
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, c in enumerate(daily.columns):
        ax.plot(daily.index, daily[c], "o-", ms=3, color=PALETTE[i], label=c)
    ax.axhline(1 - alpha, color="black", ls="--", lw=1, label="target 90%")
    ax.set_ylabel("daily empirical coverage")
    ax.set_title("Conformal coverage over the test period (post concept-drift)")
    ax.legend(fontsize=7, ncol=2)
    savefig(fig, "conformal_coverage_over_time")

    # (c) epistemic uncertainty vs error
    pr = b.predict(s.test)
    err = (pr["p"] - y) ** 2
    rho = float(pd.Series(pr["ensemble_std"]).corr(pd.Series(err), method="spearman"))
    order = np.argsort(pr["ensemble_std"])
    fracs = np.linspace(0.1, 1.0, 10)
    rc = [{"coverage": float(f), "brier_on_retained": float(err[order[: int(f * len(err))]].mean())} for f in fracs]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.plot([r["coverage"] for r in rc], [r["brier_on_retained"] for r in rc], "o-")
    ax.set_xlabel("fraction of decisions retained (lowest ensemble std first)")
    ax.set_ylabel("Brier on retained")
    ax.set_title("Risk–coverage: abstaining on epistemic uncertainty")
    savefig(fig, "risk_coverage")

    cset = [b.conformal_cls.predict_set(float(p)) for p in pr["p"]]
    sizes = pd.Series([len(c) for c in cset]).value_counts(normalize=True).sort_index().to_dict()
    out = {
        "calibration": cal_rows,
        "conformal": conf_rows,
        "coverage_by_meter": by_meter,
        "daily_coverage": daily.reset_index(names="day").to_dict("records"),
        "ensemble_std_vs_sq_error_spearman": rho,
        "risk_coverage": rc,
        "conformal_set_size_distribution": sizes,
        "conformal_set_coverage": float(np.mean([yy in c for yy, c in zip(y, cset, strict=True)])),
    }
    save_json("uncertainty", out)
    print(pd.DataFrame(cal_rows).round(4).to_string(index=False))
    print(pd.DataFrame(conf_rows).round(4).to_string(index=False))
    print("by meter", {k: {m: round(v, 3) for m, v in d.items()} for k, d in by_meter.items()})
    print("spearman", round(rho, 3), "sets", sizes)
    return out


if __name__ == "__main__":
    main()
