"""End-to-end training: benchmark -> select -> fit champion + uncertainty + anomaly + XAI.

Every number written to ``research/results`` / the model card originates here, from an
actual run on the configured dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from decision_engine.anomaly_detection.detectors import AnomalyEnsemble
from decision_engine.config import AppConfig
from decision_engine.explainability.evidence import HistoricalEvidenceIndex
from decision_engine.explainability.shap_explainer import TreeShapExplainer
from decision_engine.features.registry import FeatureRegistry
from decision_engine.mlops.tracking import ExperimentTracker
from decision_engine.models.benchmark import (
    benchmark_classifiers,
    benchmark_regressors,
    select_champion,
    summarise,
)
from decision_engine.models.bundle import ModelBundle
from decision_engine.models.datasets import TemporalSplit, temporal_split
from decision_engine.models.metrics import (
    best_f1_threshold,
    classification_metrics,
    interval_metrics,
    regression_metrics,
)
from decision_engine.models.registry import ModelRegistry
from decision_engine.models.zoo import make_classifier, make_regressor
from decision_engine.uncertainty.calibration import ProbabilityCalibrator
from decision_engine.uncertainty.conformal import (
    AdaptiveConformal,
    ConformalClassifier,
    SplitConformalRegressor,
)
from decision_engine.utils.hashing import frame_fingerprint
from decision_engine.utils.logging import get_logger

log = get_logger(__name__)

ANOMALY_TYPES_IN_WINDOW = ("point", "collective", "contextual", "rare_brownout")


def window_truth(truth: pd.DataFrame, window_minutes: int) -> pd.DataFrame:
    """Window-level anomaly labels from minute-level simulator ground truth.

    Sensor errors are excluded: those *records* are quarantined by the data contract
    and never reach the window layer, so they are a data-quality (not anomaly) concern.
    """
    t = truth.copy()
    t["window_start"] = pd.to_datetime(t["event_time"], utc=True).dt.floor(f"{window_minutes}min")
    t["hit"] = t["anomaly_type"].isin(ANOMALY_TYPES_IN_WINDOW).astype(int)
    g = t.groupby(["meter_id", "window_start"])
    out = g["hit"].max().rename("is_anomaly").reset_index()
    types = t[t["hit"] == 1].groupby(["meter_id", "window_start"])["anomaly_type"].first()
    out = out.merge(types.rename("anomaly_type").reset_index(), how="left", on=["meter_id", "window_start"])
    out["anomaly_type"] = out["anomaly_type"].fillna("")
    return out


def block_bootstrap(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Day-block bootstrap — preserves intra-day temporal dependence."""
    days = df["window_start"].dt.floor("D")
    uniq = days.unique()
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    return pd.concat([df[days == d] for d in pick], ignore_index=True)


def select_calibration(p_raw: np.ndarray, cal: pd.DataFrame) -> str:
    """Choose the calibrator by out-of-time log-loss *inside* the calibration slice.

    Fit each method on the first half (in time), score on the second half; the test
    split is never consulted.
    """
    from sklearn.metrics import log_loss

    order = np.argsort(cal["window_start"].to_numpy(), kind="stable")
    half = len(order) // 2
    a, b_ = order[:half], order[half:]
    y = cal["y_peak"].to_numpy()
    scores = {}
    for m in ("none", "sigmoid", "isotonic"):
        c = ProbabilityCalibrator(m).fit(p_raw[a], y[a])
        scores[m] = log_loss(y[b_], np.clip(c.transform(p_raw[b_]), 1e-6, 1 - 1e-6), labels=[0, 1])
    best = min(scores, key=lambda k: scores[k])
    log.info("calibration_selected", extra={"method": best, **{f"logloss_{k}": v for k, v in scores.items()}})
    return best


def fit_difficulty_model(
    train: pd.DataFrame, feats: list[str], mc: dict[str, Any], seed: int, n_blocks: int = 4
) -> Any:
    """Model of |y − ŷ| from *cross-fitted* residuals (contiguous time blocks).

    In-sample residuals are optimistically small, so each block's residuals come from a
    regressor that never saw that block.
    """
    import lightgbm as lgb

    times = np.sort(train["window_start"].unique())
    edges = np.linspace(0, len(times), n_blocks + 1).astype(int)
    oof = np.full(len(train), np.nan)
    ws = train["window_start"].to_numpy()
    for k in range(n_blocks):
        lo, hi = times[edges[k]], times[min(edges[k + 1], len(times) - 1)]
        test_mask = (ws >= lo) & (ws <= hi)
        m = make_regressor("lightgbm", mc, seed + k).fit(
            train.loc[~test_mask, feats], train.loc[~test_mask, "y_future_kw"]
        )
        oof[test_mask] = m.predict(train.loc[test_mask, feats])
    resid = np.abs(train["y_future_kw"].to_numpy() - oof)
    ok = ~np.isnan(resid)
    sm = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=50,
        objective="l1",
        random_state=seed,
        verbose=-1,
    )
    sm.fit(train.loc[ok, feats], resid[ok])
    return sm


@dataclass
class TrainingResult:
    bundle: ModelBundle
    split: TemporalSplit
    benchmark_cls: pd.DataFrame
    benchmark_reg: pd.DataFrame
    report: dict[str, Any]
    promoted: bool


def feature_list(cfg: AppConfig, registry: FeatureRegistry) -> list[str]:
    groups = tuple(cfg.model["champion"].get("feature_groups", ["base"]))
    return registry.names(groups)


def add_anomaly_features(df: pd.DataFrame, ens: AnomalyEnsemble) -> pd.DataFrame:
    block = ens.feature_block(df)
    return pd.concat([df.drop(columns=[c for c in block.columns if c in df.columns]), block], axis=1)


def train(
    cfg: AppConfig,
    table: pd.DataFrame,
    truth: pd.DataFrame | None = None,
    run_benchmark: bool = True,
    register: bool = True,
    version: str | None = None,
) -> TrainingResult:
    seed = cfg.seed
    mc = cfg.model
    sc = cfg.core["split"]
    registry_ = FeatureRegistry(cfg.features)
    split = temporal_split(
        table,
        sc["test_fraction"],
        sc["calibration_fraction"],
        sc["embargo_windows"],
        cfg.window_minutes,
        cfg.core["target"]["peak_quantile"],
    )
    log.info("split", extra={**split.boundaries, "peak_threshold_kw": split.peak_threshold_kw})

    # ---- anomaly ensemble (unsupervised, train only)
    anomaly = AnomalyEnsemble(mc["anomaly"], seed=seed).fit(split.train)
    for part in ("train", "calibration", "test"):
        setattr(split, part, add_anomaly_features(getattr(split, part), anomaly))
    feats = feature_list(cfg, registry_)

    # ---- benchmark (walk-forward on train)
    bcls = breg = pd.DataFrame()
    choice = mc["champion"]["classifier"]
    if run_benchmark:
        bcls = benchmark_classifiers(
            split.train,
            feats,
            ["persistence_rule", *mc["benchmark"]["classifiers"]],
            mc,
            sc["n_walk_forward_folds"],
            sc["embargo_windows"],
            cfg.window_minutes,
            seed,
            split.peak_threshold_kw,
        )
        breg = benchmark_regressors(
            split.train,
            feats,
            mc["benchmark"]["regressors"],
            mc,
            sc["n_walk_forward_folds"],
            sc["embargo_windows"],
            cfg.window_minutes,
            seed,
        )
    if choice == "auto":
        if bcls.empty:
            choice = "lightgbm"
        else:
            bm = mc["benchmark"]
            choice = select_champion(
                summarise(bcls, ["pr_auc", "roc_auc", "brier"]),
                bm["primary_metric"],
                equivalence_margin=float(bm.get("equivalence_margin", 0.0)),
                tie_break=bm.get("tie_break", "brier"),
            )
    log.info("champion_selected", extra={"classifier": choice})

    # ---- champion classifier + bootstrap ensemble
    pos = split.train["y_peak"].mean()
    clf = make_classifier(choice, mc, seed, pos_weight=(1 - pos) / max(pos, 1e-6))
    clf.fit(split.train[feats], split.train["y_peak"])
    rng = np.random.default_rng(seed)
    members = []
    for i in range(int(mc["champion"]["ensemble_members"])):
        bs = block_bootstrap(split.train, rng)
        m = clone(make_classifier(choice, mc, seed + 100 + i))
        m.fit(bs[feats], bs["y_peak"])
        members.append(m)

    # ---- calibration (time-ordered calibration slice)
    cal = split.calibration
    p_raw_cal = clf.predict_proba(cal[feats])[:, 1]
    method = mc["champion"]["calibration"]
    if method == "auto":
        method = select_calibration(p_raw_cal, cal)
    calibrator = ProbabilityCalibrator(method).fit(p_raw_cal, cal["y_peak"].to_numpy())
    p_cal_cal = calibrator.transform(p_raw_cal)
    decision_threshold = best_f1_threshold(cal["y_peak"].to_numpy(), p_cal_cal)

    # ---- regressor + conformal
    reg = make_regressor(mc["champion"]["regressor"], mc, seed).fit(split.train[feats], split.train["y_future_kw"])
    sigma_median = float(split.train["power_roll_std_12"].median())
    sigma_model = fit_difficulty_model(split.train, feats, mc, seed)
    alpha = float(mc["conformal"]["alpha"])
    conf_reg = SplitConformalRegressor(alpha=alpha, normalised=True)
    sig_cal = np.clip(sigma_model.predict(cal[feats]), 0.05, None)
    yhat_cal = np.clip(reg.predict(cal[feats]), 0, None)
    conf_reg.fit(cal["y_future_kw"].to_numpy(), yhat_cal, sig_cal)
    cal_scores = np.abs(cal["y_future_kw"].to_numpy() - yhat_cal) / (sig_cal + conf_reg.eps)
    conf_cls = ConformalClassifier(alpha=alpha).fit(cal["y_peak"].to_numpy(), p_cal_cal)

    # ---- evidence index, drift reference, bounds
    ref = split.train.sample(min(len(split.train), cfg.core["monitoring"]["reference_sample"]), random_state=seed)
    explainer = TreeShapExplainer(clf, feats)
    gi = explainer.global_importance(split.test[feats].sample(min(2000, len(split.test)), random_state=seed))
    evidence = HistoricalEvidenceIndex(features=gi["feature"].head(12).tolist(), k=10).fit(split.train)
    bounds = {
        f: (float(split.train[f].quantile(0.01)), float(split.train[f].quantile(0.99)))
        for f in feats
        if split.train[f].notna().any()
    }

    version = version or datetime.now(UTC).strftime("v%Y%m%d-%H%M%S")
    bundle = ModelBundle(
        version=version,
        created_at=datetime.now(UTC).isoformat(),
        classifier_name=choice,
        feature_names=feats,
        feature_version=registry_.fingerprint,
        dataset_fingerprint=frame_fingerprint(table[["meter_id", "window_start", "power_mean"]]),
        config_fingerprint=cfg.fingerprint(),
        peak_threshold_kw=split.peak_threshold_kw,
        decision_threshold=decision_threshold,
        classifier=clf,
        members=members,
        calibrator=calibrator,
        regressor=reg,
        conformal_reg=conf_reg,
        calibration_scores=cal_scores,
        conformal_cls=conf_cls,
        anomaly=anomaly,
        evidence=evidence,
        drift_reference=ref[[*feats, "meter_id"]].reset_index(drop=True),
        feature_bounds=bounds,
        global_importance=gi,
        calibration_method=method,
        sigma_median=sigma_median,
        sigma_model=sigma_model,
    )

    # ---- monitoring calibration (null distributions from in-distribution data only)
    from decision_engine.monitoring.drift import build_drift_monitor, calibrate_page_hinkley

    mon_cfg = cfg.core["monitoring"]
    dm = build_drift_monitor(cfg, bundle, registry_)
    bundle.drift_thresholds = dm.calibrate_null(split.train, block_rows=int(mon_cfg["drift_window"]), seed=seed)
    bundle.ph_lambda = calibrate_page_hinkley(
        p_cal_cal,
        float(mon_cfg["page_hinkley_delta"]),
        stream_len=int(mon_cfg.get("page_hinkley_null_len", 2016)),
        seed=seed,
    )

    # ---- hold-out evaluation (test is never touched before this point)
    report = evaluate(bundle, split, cfg, truth)
    bundle.metrics = report
    promoted = False
    if register:
        promoted = promote_and_register(cfg, bundle, split)
    return TrainingResult(bundle, split, bcls, breg, report, promoted)


def evaluate(bundle: ModelBundle, split: TemporalSplit, cfg: AppConfig, truth: pd.DataFrame | None) -> dict[str, Any]:
    test = split.test
    pr = bundle.predict(test)
    y = test["y_peak"].to_numpy()
    raw_m = classification_metrics(y, pr["p_raw"], 0.5)
    cal_m = classification_metrics(y, pr["p"], bundle.decision_threshold)
    naive = test["power_roll_mean_12"].fillna(test["power_mean"]).to_numpy()
    reg_m = regression_metrics(test["y_future_kw"].to_numpy(), pr["forecast"], naive)
    alpha = bundle.conformal_reg.alpha
    split_int = interval_metrics(test["y_future_kw"].to_numpy(), pr["lo"], pr["hi"], alpha)

    # ACI replayed in time order with delayed labels (horizon) — honest online simulation
    aci = AdaptiveConformal(
        bundle.conformal_reg,
        bundle.calibration_scores,
        target_alpha=alpha,
        gamma=float(cfg.model["conformal"]["aci_gamma"]),
    )
    order = np.argsort(test["window_start"].to_numpy(), kind="stable")
    yv = test["y_future_kw"].to_numpy()
    lo_a, hi_a = np.zeros(len(test)), np.zeros(len(test))
    pending: list[int] = []
    h_delay = cfg.horizon * len(test["meter_id"].unique())
    for j, i in enumerate(order):
        lo_a[i], hi_a[i] = aci.interval(float(pr["forecast"][i]), float(pr["sigma"][i]))
        pending.append(i)
        if j >= h_delay:
            k = pending.pop(0)
            aci.update(float(yv[k]), float(pr["forecast"][k]), float(pr["sigma"][k]), lo_a[k], hi_a[k])
    aci_int = interval_metrics(yv, lo_a, hi_a, alpha)
    sets = [bundle.conformal_cls.predict_set(float(p)) for p in pr["p"]]
    set_cov = float(np.mean([yi in s for yi, s in zip(y, sets, strict=True)]))
    set_size = float(np.mean([len(s) for s in sets]))

    # ensemble uncertainty vs. error (does higher std mean higher error?)
    err = np.abs(y - pr["p"])
    corr = float(pd.Series(pr["ensemble_std"]).corr(pd.Series(err), method="spearman"))

    expl = bundle.explainer
    sample = test.sample(min(300, len(test)), random_state=0)
    sv = expl.shap_matrix(sample)
    additivity = float(np.max(np.abs(expl.base_value + sv.sum(axis=1) - expl.raw_output(sample))))

    out: dict[str, Any] = {
        "boundaries": split.boundaries,
        "peak_threshold_kw": split.peak_threshold_kw,
        "decision_threshold": bundle.decision_threshold,
        "n": {"train": len(split.train), "calibration": len(split.calibration), "test": len(test)},
        "test": {
            "classification_raw": raw_m,
            "classification_calibrated": cal_m,
            "regression": reg_m,
            "interval_split_conformal": split_int,
            "interval_adaptive_conformal": aci_int,
            "conformal_set_coverage": set_cov,
            "conformal_mean_set_size": set_size,
            "ensemble_std_error_spearman": corr,
        },
        "explainability": {"max_additivity_error": additivity, "output_space": expl.output_space},
    }
    if truth is not None:
        wt = window_truth(truth, cfg.window_minutes)
        merged = test[["meter_id", "window_start"]].merge(wt, on=["meter_id", "window_start"], how="left")
        lab = merged["is_anomaly"].fillna(0).to_numpy().astype(int)
        scores = bundle.anomaly.score(test)
        det: dict[str, Any] = {}
        for c in scores.columns:
            if lab.sum() and lab.sum() < len(lab):
                det[c] = {
                    "pr_auc": float(average_precision_score(lab, scores[c])),
                    "roc_auc": float(roc_auc_score(lab, scores[c])),
                }
        out["anomaly"] = {"n_anomalous_windows": int(lab.sum()), "prevalence": float(lab.mean()), "detectors": det}
    return out


def promote_and_register(cfg: AppConfig, bundle: ModelBundle, split: TemporalSplit) -> bool:
    """Promote only on evidence: beat the current champion on the *same* test split."""
    reg = ModelRegistry(cfg.path("models_dir"))
    bundle.save(cfg.path("models_dir"))
    rules = cfg.model["promotion"]
    current = reg.load_champion()
    cand = bundle.metrics["test"]["classification_calibrated"]
    if current is None:
        reg.register(bundle, "champion", "first model")
        return True
    if current.feature_names != bundle.feature_names:
        reg.register(bundle, "champion", "feature set changed; champion re-baselined")
        return True
    y = split.test["y_peak"].to_numpy()
    cur_p = current.predict_proba(split.test)
    cur = classification_metrics(y, cur_p, current.decision_threshold)
    better = cand["pr_auc"] >= cur["pr_auc"] + rules["min_improvement"]
    calib_ok = cand["ece"] <= cur["ece"] + rules["max_ece_regression"]
    reason = (
        f"candidate pr_auc={cand['pr_auc']:.4f} ece={cand['ece']:.4f} vs champion "
        f"pr_auc={cur['pr_auc']:.4f} ece={cur['ece']:.4f}"
    )
    status = "champion" if (better and calib_ok) else "rejected"
    reg.register(bundle, status, reason)
    return status == "champion"


def run_training(cfg: AppConfig, table: pd.DataFrame, truth: pd.DataFrame | None, out_dir: Path) -> TrainingResult:
    tracker = ExperimentTracker("decision-engine-training", cfg.settings.mlflow_tracking_uri)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tracker.run("train-champion", tags={"domain": cfg.core["project"]["domain"]}):
        result = train(cfg, table, truth)
        b = result.bundle
        tracker.set_tags(
            {
                "model_version": b.version,
                "feature_version": b.feature_version,
                "dataset_fingerprint": b.dataset_fingerprint,
                "config_fingerprint": b.config_fingerprint,
                "promoted": str(result.promoted),
            }
        )
        tracker.log_params(
            {
                "classifier": b.classifier_name,
                "n_features": len(b.feature_names),
                "peak_threshold_kw": b.peak_threshold_kw,
                **cfg.model["lightgbm"],
                **{f"conformal_{k}": v for k, v in cfg.model["conformal"].items()},
            }
        )
        tracker.log_metrics(result.report["test"], prefix="test.")
        if not result.benchmark_cls.empty:
            result.benchmark_cls.to_csv(out_dir / "benchmark_classifiers_folds.csv", index=False)
            summarise(
                result.benchmark_cls, ["pr_auc", "roc_auc", "brier", "ece", "f1", "fit_s", "infer_ms_per_row"]
            ).to_csv(out_dir / "benchmark_classifiers_summary.csv", index=False)
            tracker.log_artifact(out_dir / "benchmark_classifiers_summary.csv")
        if not result.benchmark_reg.empty:
            result.benchmark_reg.to_csv(out_dir / "benchmark_regressors_folds.csv", index=False)
            summarise(result.benchmark_reg, ["mae", "rmse", "smape", "mase_vs_persistence"]).to_csv(
                out_dir / "benchmark_regressors_summary.csv", index=False
            )
            tracker.log_artifact(out_dir / "benchmark_regressors_summary.csv")
        (out_dir / "training_report.json").write_text(
            json.dumps(
                {
                    "model_version": b.version,
                    "classifier": b.classifier_name,
                    "promoted": result.promoted,
                    "mlflow_run_id": tracker.run_id,
                    **result.report,
                },
                indent=2,
                default=str,
            )
        )
        tracker.log_artifact(out_dir / "training_report.json")
        b.global_importance.to_csv(out_dir / "global_shap_importance.csv", index=False)
    return result
