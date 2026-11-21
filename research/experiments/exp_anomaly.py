"""Experiment 8: anomaly detection against injected ground truth.

* Per-detector PR-AUC / ROC-AUC on calibration and test windows.
* Per-anomaly-type recall at the alert threshold.
* Ensemble composition chosen by leave-one-detector-out on the **calibration** period, then
  reported once on test (no test peeking).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from common import PALETTE, load_context, plt, save_json, savefig
from sklearn.metrics import average_precision_score, roc_auc_score

from decision_engine.anomaly_detection.detectors import ECDF
from decision_engine.models.training import window_truth


def labels(ctx: Any, df: pd.DataFrame) -> pd.DataFrame:
    wt = window_truth(ctx.truth, ctx.cfg.window_minutes)
    m = df[["meter_id", "window_start"]].merge(wt, on=["meter_id", "window_start"], how="left")
    m["is_anomaly"] = m["is_anomaly"].fillna(0).astype(int)
    m["anomaly_type"] = m["anomaly_type"].fillna("")
    return m


def ensemble(scores: pd.DataFrame, members: list[str], ref: pd.DataFrame) -> np.ndarray:
    raw = scores[[f"{m}_pct" for m in members]].mean(axis=1).to_numpy()
    ref_raw = ref[[f"{m}_pct" for m in members]].mean(axis=1).to_numpy()
    return ECDF(ref_raw)(raw)


def main() -> dict[str, Any]:
    ctx = load_context()
    if ctx.truth is None:
        raise SystemExit("requires synthetic ground truth")
    b, s = ctx.bundle, ctx.split
    from decision_engine.anomaly_detection.detectors import AnomalyEnsemble

    acfg = {
        **ctx.cfg.model["anomaly"],
        "detectors": ["robust_zscore", "isolation_forest", "lof", "autoencoder", "cusum"],
    }
    full_ens = AnomalyEnsemble(acfg, seed=ctx.cfg.seed).fit(s.train)  # all implemented detectors
    dets = full_ens.detectors
    sc = {k: full_ens.score(getattr(s, k)) for k in ("train", "calibration", "test")}
    lab = {k: labels(ctx, getattr(s, k)) for k in ("calibration", "test")}

    per = []
    for part in ("calibration", "test"):
        y = lab[part]["is_anomaly"].to_numpy()
        for c in [f"{d}_pct" for d in dets] + ["anomaly_score"]:
            per.append(
                {
                    "split": part,
                    "detector": c.removesuffix("_pct"),
                    "prevalence": float(y.mean()),
                    "pr_auc": float(average_precision_score(y, sc[part][c])),
                    "roc_auc": float(roc_auc_score(y, sc[part][c])),
                }
            )
    per_df = pd.DataFrame(per)

    # leave-one-out composition on calibration
    y_cal = lab["calibration"]["is_anomaly"].to_numpy()
    comp = [
        {
            "members": "all",
            "cal_pr_auc": float(average_precision_score(y_cal, ensemble(sc["calibration"], dets, sc["train"]))),
        }
    ]
    for d in dets:
        mem = [x for x in dets if x != d]
        comp.append(
            {
                "members": f"all - {d}",
                "cal_pr_auc": float(average_precision_score(y_cal, ensemble(sc["calibration"], mem, sc["train"]))),
            }
        )
    comp_df = pd.DataFrame(comp).sort_values("cal_pr_auc", ascending=False)
    best = comp_df.iloc[0]["members"]
    best_members = dets if best == "all" else [x for x in dets if x != best.split(" - ")[1]]
    y_test = lab["test"]["is_anomaly"].to_numpy()
    test_all = ensemble(sc["test"], dets, sc["train"])
    test_best = ensemble(sc["test"], best_members, sc["train"])
    thr = ctx.cfg.core["alerting"]["anomaly_alert"]

    by_type = []
    lt = lab["test"]
    for t in sorted(x for x in lt["anomaly_type"].unique() if x):
        m = (lt["anomaly_type"] == t).to_numpy()
        by_type.append(
            {
                "type": t,
                "n_windows": int(m.sum()),
                "recall_all": float((test_all[m] >= thr).mean()),
                "recall_selected": float((test_best[m] >= thr).mean()),
            }
        )
    fpr = {
        "all": float((test_all[y_test == 0] >= thr).mean()),
        "selected": float((test_best[y_test == 0] >= thr).mean()),
    }

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    pt = per_df[per_df["split"] == "test"].sort_values("pr_auc")
    ax.barh(
        pt["detector"], pt["pr_auc"], color=[PALETTE[1] if d == "anomaly_score" else PALETTE[0] for d in pt["detector"]]
    )
    ax.axvline(pt["prevalence"].iloc[0], color="black", ls="--", lw=1, label="random (prevalence)")
    ax.set_xlabel("PR-AUC vs injected anomalies (test windows)")
    ax.set_title("Anomaly detectors vs ensemble")
    ax.legend(fontsize=8)
    savefig(fig, "anomaly_detectors")

    deployed = b.anomaly.score(s.test)["anomaly_score"].to_numpy()
    out = {
        "deployed_members": b.anomaly.detectors,
        "test_pr_auc_deployed": float(average_precision_score(y_test, deployed)),
        "test_fpr_deployed": float((deployed[y_test == 0] >= thr).mean()),
        "per_detector": per_df.to_dict("records"),
        "composition_calibration": comp_df.to_dict("records"),
        "selected_members": best_members,
        "test_pr_auc_all": float(average_precision_score(y_test, test_all)),
        "test_pr_auc_selected": float(average_precision_score(y_test, test_best)),
        "recall_by_type_at_alert_threshold": by_type,
        "false_positive_rate_at_alert_threshold": fpr,
        "alert_threshold": thr,
    }
    save_json("anomaly", out)
    print(per_df.round(3).to_string(index=False))
    print(comp_df.round(3).to_string(index=False))
    print({k: v for k, v in out.items() if k not in ("per_detector", "composition_calibration")})
    return out


if __name__ == "__main__":
    main()
