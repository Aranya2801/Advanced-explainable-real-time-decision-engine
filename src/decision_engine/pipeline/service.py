"""DecisionService: feature row -> prediction -> uncertainty -> anomaly -> XAI -> decision.

This is the single code path used by the stream processor, the REST API and the
offline replay / research experiments, so every consumer gets identical decisions.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from decision_engine.config import AppConfig
from decision_engine.decision.engine import DecisionContext, DecisionEngine, DecisionPolicy
from decision_engine.explainability.counterfactual import (
    lever_counterfactual,
    single_feature_counterfactuals,
)
from decision_engine.features.registry import FeatureRegistry
from decision_engine.models.bundle import ModelBundle
from decision_engine.schemas import (
    Action,
    DecisionRecord,
    FeatureContribution,
    Prediction,
    RiskLevel,
)
from decision_engine.uncertainty.conformal import AdaptiveConformal
from decision_engine.utils.timing import GLOBAL_LATENCY


class DecisionService:
    def __init__(self, cfg: AppConfig, bundle: ModelBundle | None, explain: bool = True) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.registry = FeatureRegistry(cfg.features)
        self.policy = DecisionPolicy(cfg.policy)
        self.engine = DecisionEngine(self.policy)
        self.explain = explain
        self.aci: AdaptiveConformal | None = None
        if bundle is not None and cfg.model["conformal"].get("adaptive", True):
            self.aci = AdaptiveConformal(
                bundle.conformal_reg,
                bundle.calibration_scores,
                target_alpha=bundle.conformal_reg.alpha,
                gamma=float(cfg.model["conformal"]["aci_gamma"]),
            )
        self.meanings = {n: d.meaning for n, d in self.registry.definitions.items()}
        self.actionable = set(self.registry.actionable())

    @property
    def model_version(self) -> str:
        return self.bundle.version if self.bundle else "unavailable"

    def _frame(self, features: dict[str, Any]) -> pd.DataFrame:
        row = {k: (np.nan if v is None else v) for k, v in features.items()}
        X = pd.DataFrame([row])
        for f in self.registry.names(("base", "auxiliary")):
            if f not in X:
                X[f] = np.nan
        X["meter_id"] = str(features.get("meter_id", "unknown"))
        return X

    # ------------------------------------------------------------------ main entry
    def decide(
        self,
        features: dict[str, Any],
        dq_status: str = "OK",
        drift_status: str = "OK",
        stateful: bool = False,
        commit: bool = True,
        explain: bool | None = None,
    ) -> DecisionRecord:
        t_all = time.perf_counter()
        lat: dict[str, float] = {}
        meter = str(features.get("meter_id", "unknown"))
        ws = pd.Timestamp(features.get("window_start") or datetime.now(UTC))
        ws = ws.tz_localize("UTC") if ws.tzinfo is None else ws
        if self.bundle is None:
            return self._unavailable(features, meter, ws, dq_status, drift_status)
        b = self.bundle
        X = self._frame(features)

        t = time.perf_counter()
        an = b.anomaly.score(X, stateful=stateful, update_state=stateful and commit)
        block = (
            b.anomaly.feature_block(X, stateful=False)
            if any(f.startswith("anomaly_") for f in b.feature_names)
            else None
        )
        if block is not None:
            X.loc[:, block.columns] = block.to_numpy()
            X["anomaly_score"] = an["anomaly_score"].to_numpy()
        lat["anomaly_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        pr = b.predict(X)
        p = float(pr["p"][0])
        yhat = float(pr["forecast"][0])
        sigma = float(pr["sigma"][0])
        if self.aci is not None:
            lo, hi = self.aci.interval(yhat, sigma)
        else:
            lo, hi = float(pr["lo"][0]), float(pr["hi"][0])
        cset = b.conformal_cls.predict_set(p)
        lat["predict_ms"] = (time.perf_counter() - t) * 1000

        do_explain = self.explain if explain is None else explain
        top: list[FeatureContribution] = []
        cfs = []
        evidence = None
        if do_explain:
            t = time.perf_counter()
            le = b.explainer.explain_row(X)
            for name, val in le.top(6):
                fv = X[name].iloc[0]
                top.append(
                    FeatureContribution(
                        feature=name,
                        value=None if pd.isna(fv) else float(fv),
                        shap_value=round(val, 5),
                        direction="increases peak risk" if val > 0 else "decreases peak risk",
                    )
                )
            lat["shap_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            thr = b.decision_threshold
            for name, lever in self.policy.spec.get("counterfactual", {}).get("levers", {}).items():
                cfs.append(lever_counterfactual(b.predict_proba, X, name, lever, thr))
            deterministic = {"calendar", "decision_policy.tariff"}
            cand = [
                n
                for n, _ in le.top(8)
                if self.registry.definitions.get(n) is None or self.registry.definitions[n].source not in deterministic
            ][:4]
            cfs.extend(
                single_feature_counterfactuals(
                    b.predict_proba, X, cand, b.feature_bounds, thr, self.actionable, self.meanings
                )[:3]
            )
            lat["counterfactual_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            evidence = b.evidence.query(X)
            lat["evidence_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        det_cols = [c for c in an.columns if c.endswith("_pct")]
        top_det = max(det_cols, key=lambda c: float(an[c].iloc[0])) if det_cols else None
        local_hour = ws.tz_convert(self.policy.tariff.get("timezone", "UTC")).hour
        peak_hours = self.policy.tariff["peak_hours"]
        near_peak = local_hour in peak_hours or (local_hour + 1) % 24 in peak_hours
        ctx = DecisionContext(
            meter_id=meter,
            day=ws.date(),
            peak_probability=p,
            forecast_kw=yhat,
            interval_low_kw=lo,
            interval_high_kw=hi,
            peak_threshold_kw=b.peak_threshold_kw,
            conformal_set=cset,
            ensemble_std=float(pr["ensemble_std"][0]),
            anomaly_score=float(an["anomaly_score"].iloc[0]),
            anomaly_top_detector=top_det.removesuffix("_pct") if top_det else None,
            completeness=float(features.get("completeness") or 0.0),
            dq_status=dq_status,
            drift_status=drift_status,
            in_or_near_peak=near_peak,
            decision_threshold=b.decision_threshold,
        )
        out = self.engine.decide(ctx, commit=commit)
        lat["decision_ms"] = (time.perf_counter() - t) * 1000
        lat["total_ms"] = (time.perf_counter() - t_all) * 1000
        for k, v in lat.items():
            GLOBAL_LATENCY.record(f"service.{k}", v)

        anomaly_flags = {c.removesuffix("_pct"): round(float(an[c].iloc[0]), 4) for c in an.columns}
        return DecisionRecord(
            meter_id=meter,
            window_start=ws.to_pydatetime(),
            decision=out.decision,
            recommended_action=out.action,
            action_description=self.policy.action(out.action)["description"],
            risk_score=round(out.risk_score, 4),
            risk_level=out.risk_level,
            confidence=round(out.confidence, 4),
            prediction=Prediction(
                model_version=b.version,
                peak_probability=round(p, 5),
                raw_score=round(float(pr["p_raw"][0]), 5),
                forecast_kw=round(yhat, 4),
                interval_low_kw=round(lo, 4),
                interval_high_kw=round(hi, 4),
                interval_coverage_target=1 - b.conformal_reg.alpha,
                conformal_set=cset,
                ensemble_std=round(float(pr["ensemble_std"][0]), 5),
                peak_threshold_kw=round(b.peak_threshold_kw, 4),
                difficulty_sigma=round(sigma, 5),
            ),
            anomaly_score=round(float(an["anomaly_score"].iloc[0]), 5),
            anomaly_flags=anomaly_flags,
            is_anomalous=float(an["anomaly_score"].iloc[0]) >= self.cfg.core["alerting"]["anomaly_alert"],
            expected_impact=out.expected_impact,
            expected_costs=out.expected_costs,
            reasoning=out.reasoning,
            top_factors=top,
            counterfactuals=cfs,
            historical_evidence=evidence,
            data_quality={
                "status": dq_status,
                "completeness": ctx.completeness,
                "guardrails": out.guardrails_triggered,
            },
            drift_status=drift_status,
            model_version=b.version,
            feature_version=b.feature_version,
            policy_version=self.policy.version,
            features={k: (None if pd.isna(v) else float(v)) for k, v in X.iloc[0].items() if k in b.feature_names},
            latency_ms={k: round(v, 3) for k, v in lat.items()},
        )

    def _unavailable(
        self, features: dict[str, Any], meter: str, ws: pd.Timestamp, dq: str, drift: str
    ) -> DecisionRecord:
        """Graceful degradation: no model -> explicit abstention, never a silent default."""
        return DecisionRecord(
            meter_id=meter,
            window_start=ws.to_pydatetime(),
            decision="ABSTAIN",
            recommended_action=Action.HOLD_FOR_REVIEW,
            action_description=self.policy.action(Action.HOLD_FOR_REVIEW)["description"],
            risk_score=0.0,
            risk_level=RiskLevel.LOW,
            confidence=0.0,
            prediction=Prediction(
                model_version="unavailable",
                peak_probability=float("nan"),
                raw_score=float("nan"),
                forecast_kw=float("nan"),
                interval_low_kw=float("nan"),
                interval_high_kw=float("nan"),
                interval_coverage_target=0.0,
                conformal_set=[0, 1],
                ensemble_std=float("nan"),
                peak_threshold_kw=float("nan"),
            ),
            anomaly_score=0.0,
            anomaly_flags={},
            is_anomalous=False,
            expected_impact={},
            expected_costs={},
            reasoning=["Model bundle unavailable — the engine abstains instead of guessing."],
            top_factors=[],
            counterfactuals=[],
            historical_evidence=None,
            data_quality={"status": dq},
            drift_status=drift,
            model_version="unavailable",
            feature_version=self.registry.fingerprint,
            policy_version=self.policy.version,
            features={k: v for k, v in features.items() if isinstance(v, int | float)},
        )
