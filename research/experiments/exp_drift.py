"""Experiment 6: drift detection on the full timeline with known injected shifts.

Ground truth (from config/streaming_config.yaml):
  * concept drift — EV charger on meter-002 from day 45
  * covariate shift — voltage offset on all meters from day 52

We measure (a) daily PSI / KS per feature against the training reference and the detection
delay of the importance-weighted monitor, and (b) concept drift via daily Brier per meter and
Page-Hinkley alarms on the per-window squared error stream.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig

from decision_engine.monitoring.drift import PageHinkley, build_drift_monitor
from decision_engine.pipeline.service import DecisionService


def main() -> dict[str, Any]:
    ctx = load_context()
    b, cfg = ctx.bundle, ctx.cfg
    sim = cfg.streaming["simulator"]
    t0 = pd.Timestamp(sim["start_time"])
    ev_day, volt_day = sim["concept_drift"]["start_day"], sim["distribution_shift"]["start_day"]
    full = pd.concat([ctx.split.train, ctx.split.calibration, ctx.split.test], ignore_index=True)
    full["day"] = ((full["window_start"] - t0).dt.total_seconds() // 86400).astype(int)
    mon = build_drift_monitor(cfg, b, DecisionService(cfg, b).registry)
    rows_per_day = 288 * full["meter_id"].nunique()
    naive = build_drift_monitor(cfg, b, DecisionService(cfg, b).registry)
    naive.thresholds = {}  # textbook fixed thresholds, for comparison
    mon.calibrate_null(ctx.split.train, block_rows=rows_per_day, seed=0)

    # (a) daily data-drift report
    rows = []
    for d, g in full.groupby("day"):
        if len(g) < 200:
            continue
        rep = mon.compute(g)
        rep_naive = naive.compute(g)
        f = {r["feature"]: r for r in rep["features"]}
        rows.append(
            {
                "day": int(d),
                "overall": rep["overall"],
                "overall_fixed_thresholds": rep_naive["overall"],
                "drift_impact": rep["drift_impact"],
                "voltage_status": f["voltage_mean"]["status"],
                "n_alert": rep["n_alert"],
                "psi_voltage_mean": f["voltage_mean"]["psi"],
                "psi_power_mean": f["power_mean"]["psi"],
                "psi_sub3_wh": f["sub3_wh"]["psi"],
                "ks_voltage_mean": f["voltage_mean"]["ks_stat"],
            }
        )
    daily = pd.DataFrame(rows)
    train_end = int(full.loc[full["window_start"] <= ctx.split.train["window_start"].max(), "day"].max())
    post = daily[daily["day"] > train_end]
    first_volt_alert = post.loc[post["voltage_status"] == "ALERT", "day"].min()
    in_train = daily["day"] <= train_end
    false_alarm_days = int((in_train & (daily["overall"] == "ALERT")).sum())
    false_alarm_days_fixed = int((in_train & (daily["overall_fixed_thresholds"] == "ALERT")).sum())
    alert_days_post = daily.loc[~in_train, ["day", "overall", "overall_fixed_thresholds", "voltage_status"]]

    # (b) concept drift: daily Brier by meter (calibration + test, i.e. unseen periods)
    unseen = pd.concat([ctx.split.calibration, ctx.split.test], ignore_index=True)
    unseen["p"] = b.predict_proba(unseen)
    unseen["sq"] = (unseen["p"] - unseen["y_peak"]) ** 2
    unseen["resid"] = unseen["sq"] - unseen["p"] * (1 - unseen["p"])
    unseen["day"] = ((unseen["window_start"] - t0).dt.total_seconds() // 86400).astype(int)
    brier = unseen.groupby(["day", "meter_id"])["sq"].mean().unstack()
    ph_alarms: dict[str, list[int]] = {}
    for m, g in unseen.sort_values("window_start").groupby("meter_id"):
        ph = PageHinkley(
            cfg.core["monitoring"]["page_hinkley_delta"],
            float(b.ph_lambda or 3.0),
            cfg.core["monitoring"]["page_hinkley_min_samples"],
            known_mean=0.0,
        )
        ph_alarms[m] = [int(d) for d, x in zip(g["day"], g["resid"], strict=True) if ph.update(float(x))]
    pre = brier[brier.index < ev_day]
    postc = brier[brier.index >= ev_day]
    brier_shift = {
        m: {"before_ev_day": float(pre[m].mean()), "after_ev_day": float(postc[m].mean())} for m in brier.columns
    }

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True)
    ax = axes[0]
    ax.plot(daily["day"], daily["psi_voltage_mean"], "o-", ms=3, label="PSI voltage_mean")
    ax.plot(daily["day"], daily["psi_power_mean"], "s-", ms=3, label="PSI power_mean")
    ax.plot(daily["day"], daily["psi_sub3_wh"], "^-", ms=3, label="PSI sub3_wh")
    ax.axhline(cfg.core["monitoring"]["psi_alert"], color="black", ls="--", lw=1, label="PSI alert 0.25")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("PSI vs train reference")
    ax2 = axes[1]
    for i, m in enumerate(brier.columns):
        ax2.plot(brier.index, brier[m], "o-", ms=3, color=PALETTE[i], label=f"Brier {m}")
    ax2.set_ylabel("daily Brier (unseen data)")
    for a in axes:
        a.axvline(ev_day, color=PALETTE[4], lw=1.2, ls=":")
        a.axvline(volt_day, color=PALETTE[3], lw=1.2, ls=":")
        a.axvline(train_end + 0.5, color="grey", lw=1)
        a.legend(fontsize=7, ncol=2)
    axes[0].set_title("Drift: covariate shift (voltage, day 52) and concept drift (EV on meter-002, day 45)")
    ax2.set_xlabel("day (grey = end of training; red = EV installed; purple = voltage shift)")
    savefig(fig, "drift_timeline")

    out = {
        "injected": {"concept_drift_day": ev_day, "covariate_shift_day": volt_day, "train_end_day": train_end},
        "first_voltage_psi_alert_day": None if pd.isna(first_volt_alert) else int(first_volt_alert),
        "voltage_detection_delay_days": None if pd.isna(first_volt_alert) else int(first_volt_alert - volt_day),
        "false_alarm_days_in_train_period": false_alarm_days,
        "false_alarm_days_in_train_period_fixed_thresholds": false_alarm_days_fixed,
        "n_train_days": int(in_train.sum()),
        "post_train_status": alert_days_post.to_dict("records"),
        "ph_lambda": b.ph_lambda,
        "daily": daily.to_dict("records"),
        "brier_before_after_ev": brier_shift,
        "page_hinkley_alarm_days": ph_alarms,
    }
    save_json("drift", out)
    print({k: v for k, v in out.items() if k not in ("daily", "post_train_status")})
    print(alert_days_post.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
