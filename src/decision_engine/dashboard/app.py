"""Streamlit dashboard — run with ``make dashboard`` / ``decision-engine dashboard``.

Pages: Today (daily mode) · Executive Overview · Real-Time Monitoring · Explainability ·
Analytics · Data Quality · Model Monitoring · Decision History · Observability.
Every value is read from the database, the model registry or research artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from decision_engine.config import get_config
from decision_engine.dashboard.data import DashboardData

st.set_page_config(page_title="Decision Engine", page_icon="⚡", layout="wide")

ACCENT = {
    "NO_ACTION": "#10b981",
    "SHIFT_FLEXIBLE_LOAD": "#f59e0b",
    "REDUCE_LOAD_NOW": "#ef4444",
    "INVESTIGATE_ANOMALY": "#8b5cf6",
    "HOLD_FOR_REVIEW": "#64748b",
}
RISK = {"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#f97316", "CRITICAL": "#ef4444"}
CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
.kpi {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:14px 18px; height:100%;}
.kpi .label {font-size:.78rem; opacity:.7; text-transform:uppercase; letter-spacing:.04em}
.kpi .value {font-size:1.6rem; font-weight:700; margin-top:2px}
.kpi .sub {font-size:.8rem; opacity:.7}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; color:white; font-weight:600; font-size:.8rem}
.reason {font-size:.88rem; margin:2px 0}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def data() -> DashboardData:
    return DashboardData(get_config())


@st.cache_resource
def bundle() -> Any:
    return data().bundle()


@st.cache_data(ttl=5)
def decisions() -> pd.DataFrame:
    return data().decisions(get_config().core["dashboard"]["max_rows"])


@st.cache_data(ttl=5)
def predictions() -> pd.DataFrame:
    return data().predictions(get_config().core["dashboard"]["max_rows"])


@st.cache_data(ttl=5)
def features() -> pd.DataFrame:
    return data().features(get_config().core["dashboard"]["max_rows"])


def kpi(col: Any, label: str, value: str, sub: str = "", color: str | None = None) -> None:
    style = f"color:{color}" if color else ""
    col.markdown(
        f"<div class='kpi'><div class='label'>{label}</div><div class='value' style='{style}'>{value}</div>"
        f"<div class='sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def pill(text: str, color: str) -> str:
    return f"<span class='pill' style='background:{color}'>{text}</span>"


def empty_state() -> None:
    st.info(
        "No decisions yet. Start the pipeline: `make run` (local) or `docker compose up` — this page refreshes "
        "automatically."
    )


def fig_layout(fig: go.Figure, h: int = 320) -> go.Figure:
    fig.update_layout(height=h, margin={"l": 10, "r": 10, "t": 36, "b": 10}, legend={"orientation": "h", "y": -0.2})
    return fig


# --------------------------------------------------------------------------- pages
def page_today(d: pd.DataFrame) -> None:
    st.title("☀️ Today")
    st.caption("Your daily decision brief — what is happening, what will likely happen next, and what to do.")
    if d.empty:
        return empty_state()
    meters = sorted(d["meter_id"].unique())
    meter = st.selectbox("Meter", meters, index=0)
    dm = d[d["meter_id"] == meter]
    last = dm.iloc[-1]
    rec = last["record"]
    pred = rec["prediction"]
    c = st.columns(5)
    kpi(
        c[0],
        "Recommendation",
        rec["recommended_action"].replace("_", " ").title(),
        rec["decision"],
        ACCENT.get(rec["recommended_action"]),
    )
    kpi(c[1], "Risk", f"{rec['risk_score']:.2f}", rec["risk_level"], RISK.get(rec["risk_level"]))
    kpi(c[2], "P(peak next hour)", f"{pred['peak_probability']:.0%}", "calibrated probability")
    kpi(c[3], "Confidence", f"{rec['confidence']:.2f}", "trust in this decision")
    kpi(
        c[4],
        "Next-hour load",
        f"{pred['forecast_kw']:.2f} kW",
        f"90% interval {pred['interval_low_kw']:.2f}–{pred['interval_high_kw']:.2f} kW",
    )
    st.markdown(f"**What to do:** {rec['action_description']}")

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Load, forecast and uncertainty")
        f = features()
        fm = f[f["meter_id"] == meter].tail(288) if len(f) else f
        p = predictions()
        pm = p[p["meter_id"] == meter].tail(288) if len(p) else p
        fig = go.Figure()
        if len(fm):
            fig.add_trace(
                go.Scatter(
                    x=fm["window_start"], y=fm["power_mean"], name="observed load (kW)", line={"color": "#2563eb"}
                )
            )
        if len(pm):
            t = pm["window_start"] + pd.Timedelta(minutes=30)
            fig.add_trace(go.Scatter(x=t, y=pm["interval_high_kw"], line={"width": 0}, showlegend=False))
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=pm["interval_low_kw"],
                    fill="tonexty",
                    line={"width": 0},
                    fillcolor="rgba(249,115,22,.18)",
                    name="90% conformal interval",
                )
            )
            fig.add_trace(go.Scatter(x=t, y=pm["forecast_kw"], name="next-hour forecast", line={"color": "#f97316"}))
            fig.add_hline(y=pred["peak_threshold_kw"], line_dash="dash", annotation_text="peak threshold")
        st.plotly_chart(fig_layout(fig, 360), use_container_width=True)
    with right:
        st.subheader("Why?")
        for r in rec["reasoning"][:5]:
            st.markdown(f"<div class='reason'>• {r}</div>", unsafe_allow_html=True)
        if rec["top_factors"]:
            tf = pd.DataFrame(rec["top_factors"]).iloc[::-1]
            fig = px.bar(
                tf,
                x="shap_value",
                y="feature",
                orientation="h",
                color="shap_value",
                color_continuous_scale=["#10b981", "#e5e7eb", "#ef4444"],
                color_continuous_midpoint=0,
            )
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(fig_layout(fig, 260), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("What would change it?")
        for cf in rec["counterfactuals"][:3]:
            st.markdown(
                f"<div class='reason'>{'✅' if cf['achievable'] else '⛔'} {cf['statement']}</div>",
                unsafe_allow_html=True,
            )
    with c2:
        st.subheader("Historical comparison")
        ev = rec.get("historical_evidence")
        if ev:
            st.metric("Peak rate in 10 most similar past situations", f"{ev['peak_rate_among_similar']:.0%}")
            st.metric("Their mean next-hour load", f"{ev['mean_future_load_kw']:.2f} kW")
        f = features()
        fm = f[f["meter_id"] == meter]
        if len(fm) and "dev_from_yesterday" in fm:
            v = fm["dev_from_yesterday"].iloc[-1]
            if v is not None and not pd.isna(v):
                st.metric("vs same time yesterday", f"{v:+.2f} kW")
    with c3:
        st.subheader("Needs attention")
        today = dm[dm["window_start"] >= dm["window_start"].max() - pd.Timedelta(hours=24)]
        att = today[
            (today["risk_score"] >= get_config().core["alerting"]["risk_alert"])
            | today["is_anomalous"]
            | today["action"].isin(["HOLD_FOR_REVIEW", "INVESTIGATE_ANOMALY"])
        ]
        st.metric("Alerts in last 24h", len(att))
        st.metric("Anomalous windows (24h)", int(today["is_anomalous"].sum()))
        st.metric("Expected savings from actions (24h)", f"{today['expected_savings'].fillna(0).sum():.2f}")
        if len(att):
            st.dataframe(
                att[["window_start", "decision", "action", "risk_score"]].tail(8),
                hide_index=True,
                use_container_width=True,
            )
    st.caption(
        "⚠️ Recommendations support — they do not replace — your judgement. The engine abstains when data "
        "quality, drift or uncertainty make a recommendation unreliable."
    )


def page_overview(d: pd.DataFrame) -> None:
    st.title("📊 Executive Overview")
    if d.empty:
        return empty_state()
    sysm = data().system()
    latest = d.sort_values("window_start").groupby("meter_id").tail(1)
    c = st.columns(6)
    dq = (sysm.get("data_quality") or {}).get("status", "n/a")
    kpi(c[0], "System", "OK" if sysm.get("db_healthy", True) else "DEGRADED", f"model {sysm.get('model_version', '—')}")
    kpi(c[1], "Data quality", dq, "streaming contract", {"OK": "#10b981", "WARN": "#f59e0b"}.get(dq, "#ef4444"))
    kpi(c[2], "Drift", sysm.get("drift_status", "n/a"), "importance-weighted")
    kpi(c[3], "Decisions", f"{len(d):,}", f"{d['meter_id'].nunique()} meters")
    alerts = d[(d["risk_score"] >= get_config().core["alerting"]["risk_alert"]) | d["is_anomalous"]]
    kpi(c[4], "Active alerts", f"{len(alerts.tail(50))}", "risk ≥ alert or anomaly (recent)")
    kpi(c[5], "Expected savings", f"{d['expected_savings'].fillna(0).sum():.2f}", "sum over decisions")
    st.subheader("Current decision per meter")
    show = latest[
        [
            "meter_id",
            "window_start",
            "decision",
            "action",
            "risk_score",
            "risk_level",
            "confidence",
            "anomaly_score",
            "model_version",
        ]
    ]
    st.dataframe(show, hide_index=True, use_container_width=True)
    a, b = st.columns(2)
    with a:
        fig = px.histogram(d, x="action", color="action", color_discrete_map=ACCENT, title="Action distribution")
        st.plotly_chart(fig_layout(fig), use_container_width=True)
    with b:
        fig = px.line(d, x="window_start", y="risk_score", color="meter_id", title="Risk score over time")
        st.plotly_chart(fig_layout(fig), use_container_width=True)


def page_realtime(d: pd.DataFrame) -> None:
    st.title("⚡ Real-Time Monitoring")
    s = data().system()
    if not s:
        return empty_state()
    cnt = s.get("counters", {})
    c = st.columns(6)
    kpi(c[0], "Events processed", f"{cnt.get('events_in', 0):,}")
    kpi(c[1], "Events / sec (10 s)", f"{s.get('events_per_sec_10s', 0):.1f}")
    kpi(c[2], "Windows", f"{cnt.get('windows', 0):,}")
    kpi(c[3], "Quarantined", f"{cnt.get('quarantined', 0):,}")
    kpi(c[4], "Duplicates dropped", f"{cnt.get('duplicates', 0):,}")
    kpi(c[5], "Late events dropped", f"{cnt.get('late_dropped', 0):,}")
    lat = s.get("latency", {})
    if lat:
        ldf = pd.DataFrame(lat).T.reset_index(names="stage")
        fig = px.bar(
            ldf.sort_values("p50_ms"),
            x="p50_ms",
            y="stage",
            orientation="h",
            error_x=ldf["p95_ms"] - ldf["p50_ms"],
            title="Latency per stage (p50, whisker to p95), ms",
        )
        st.plotly_chart(fig_layout(fig, 380), use_container_width=True)
    if len(d):
        dd = d.copy()
        dd["minute"] = dd["timestamp"].dt.floor("1min")
        thr = dd.groupby("minute").size().reset_index(name="decisions")
        fig = px.area(thr, x="minute", y="decisions", title="Decisions per wall-clock minute")
        st.plotly_chart(fig_layout(fig, 260), use_container_width=True)
        e2e = pd.json_normalize(dd["record"].map(lambda r: r.get("latency_ms", {})))
        if "total_ms" in e2e:
            fig = px.histogram(e2e, x="total_ms", nbins=40, title="Decision-service latency distribution (ms)")
            st.plotly_chart(fig_layout(fig, 260), use_container_width=True)
    st.subheader("Watermarks (event-time progress per meter)")
    st.json(s.get("watermarks", {}))


def page_explain(d: pd.DataFrame) -> None:
    st.title("🔍 Explainability")
    b = bundle()
    tab1, tab2, tab3 = st.tabs(["Decision explanation", "Global behaviour", "Explanation quality"])
    with tab1:
        if d.empty:
            empty_state()
        else:
            opts = d.sort_values("window_start", ascending=False).head(300)
            label = opts.apply(lambda r: f"{r['window_start']:%m-%d %H:%M} · {r['meter_id']} · {r['decision']}", axis=1)
            idx = st.selectbox("Decision", range(len(opts)), format_func=lambda i: label.iloc[i])
            rec = opts.iloc[idx]["record"]
            st.markdown(
                pill(rec["recommended_action"], ACCENT.get(rec["recommended_action"], "#333"))
                + " "
                + pill(rec["risk_level"], RISK.get(rec["risk_level"], "#333")),
                unsafe_allow_html=True,
            )
            col_l, col_r = st.columns([1.1, 1])
            with col_l:
                tf = pd.DataFrame(rec["top_factors"]).iloc[::-1]
                if len(tf):
                    tf["label"] = tf.apply(
                        lambda x: f"{x['feature']} = {x['value']:.3g}" if x["value"] is not None else x["feature"],
                        axis=1,
                    )
                    fig = px.bar(
                        tf,
                        x="shap_value",
                        y="label",
                        orientation="h",
                        color="shap_value",
                        color_continuous_scale=["#10b981", "#e5e7eb", "#ef4444"],
                        color_continuous_midpoint=0,
                        title="Local SHAP contributions (log-odds of peak)",
                    )
                    fig.update_coloraxes(showscale=False)
                    st.plotly_chart(fig_layout(fig, 340), use_container_width=True)
            with col_r:
                st.markdown("**Decision reasoning**")
                for x in rec["reasoning"]:
                    st.markdown(f"<div class='reason'>• {x}</div>", unsafe_allow_html=True)
            st.markdown("**Counterfactuals** (each verified by re-running the model)")
            st.dataframe(pd.DataFrame(rec["counterfactuals"]), hide_index=True, use_container_width=True)
            if rec.get("historical_evidence"):
                st.markdown("**Supporting historical evidence** — nearest past situations and actual outcomes")
                st.dataframe(pd.DataFrame(rec["historical_evidence"]["examples"]), hide_index=True)
    with tab2:
        if b is not None:
            gi = b.global_importance.head(20).iloc[::-1]
            fig = px.bar(gi, x="mean_abs_shap", y="feature", orientation="h", title="Global importance (mean |SHAP|)")
            st.plotly_chart(fig_layout(fig, 520), use_container_width=True)
        for name, cap in [("pdp_ice_top3", "Partial dependence + ICE"), ("local_explanation_example", "Local example")]:
            p = data().figure(name)
            if p:
                st.image(str(p), caption=cap)
    with tab3:
        ex = data().result("explainability")
        if ex:
            c = st.columns(4)
            kpi(c[0], "Additivity error", f"{ex['additivity_max_error']:.1e}", "exact TreeSHAP")
            k1 = ex["deletion_test"][0]
            kpi(c[1], "Deletion faithfulness", f"{k1['ratio']:.1f}×", "top-1 vs random feature")
            kpi(c[2], "Stability (Spearman)", f"{ex['stability_spearman_mean']:.3f}", "under 1% noise")
            kpi(c[3], "SHAP ↔ permutation", f"{ex['shap_vs_permutation_spearman']:.2f}", "rank agreement")
            st.dataframe(pd.DataFrame(ex["counterfactuals"]), hide_index=True)
        p = data().figure("shap_deletion_test")
        if p:
            st.image(str(p))


def page_analytics(d: pd.DataFrame) -> None:
    st.title("📈 Analytics")
    f = features()
    if f.empty:
        return empty_state()
    meter = st.selectbox("Meter", sorted(f["meter_id"].unique()))
    fm = f[f["meter_id"] == meter]
    fig = px.line(
        fm,
        x="window_start",
        y=["power_mean", "power_roll_mean_12", "baseline_same_time_7d"],
        title="Load vs. smoothed level vs. 7-day same-time baseline (kW)",
    )
    st.plotly_chart(fig_layout(fig, 340), use_container_width=True)
    p = predictions()
    pr = p[(p["meter_id"] == meter) & p["y_future_kw"].notna()] if len(p) else p
    if len(pr):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pr["window_start"], y=pr["y_future_kw"], name="actual next-hour mean"))
        fig.add_trace(go.Scatter(x=pr["window_start"], y=pr["forecast_kw"], name="forecast"))
        fig.add_trace(go.Scatter(x=pr["window_start"], y=pr["interval_high_kw"], line={"width": 0}, showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=pr["window_start"],
                y=pr["interval_low_kw"],
                fill="tonexty",
                line={"width": 0},
                fillcolor="rgba(37,99,235,.15)",
                name="90% interval",
            )
        )
        fig.update_layout(title="Forecast vs. realised outcome (delayed labels)")
        st.plotly_chart(fig_layout(fig, 320), use_container_width=True)
        cov = ((pr["y_future_kw"] >= pr["interval_low_kw"]) & (pr["y_future_kw"] <= pr["interval_high_kw"])).mean()
        st.metric("Realised interval coverage (this meter)", f"{cov:.1%}", help="target 90%")
    fm2 = fm.copy()
    fm2["hour"] = fm2["window_start"].dt.hour
    fm2["dow"] = fm2["window_start"].dt.day_name()
    heat = fm2.pivot_table(index="dow", columns="hour", values="power_mean", aggfunc="mean")
    st.plotly_chart(
        fig_layout(
            px.imshow(heat, aspect="auto", title="Mean load by weekday × hour", color_continuous_scale="Blues"), 300
        ),
        use_container_width=True,
    )
    if len(d):
        an = d[(d["meter_id"] == meter)]
        fig = px.scatter(
            an, x="window_start", y="anomaly_score", color="is_anomalous", title="Anomaly score (ensemble percentile)"
        )
        st.plotly_chart(fig_layout(fig, 260), use_container_width=True)


def page_dq(d: pd.DataFrame) -> None:
    st.title("🧪 Data Quality")
    s = data().system()
    dq = s.get("data_quality", {})
    c = st.columns(5)
    kpi(c[0], "Status", dq.get("status", "n/a"))
    kpi(c[1], "Invalid rate", f"{dq.get('invalid_rate', 0):.2%}", "quarantined events")
    kpi(c[2], "Warning rate", f"{dq.get('warning_rate', 0):.2%}", "accepted with missing fields")
    kpi(c[3], "Freshness", f"{dq.get('freshness_s') or 0:.1f} s", "since last event")
    kpi(c[4], "Late dropped", f"{dq.get('late_dropped', 0)}", "beyond allowed lateness")
    if dq.get("violation_counts"):
        vc = pd.DataFrame(list(dq["violation_counts"].items()), columns=["rule", "count"])
        st.plotly_chart(
            fig_layout(px.bar(vc, x="rule", y="count", title="Contract violations (stream)")), use_container_width=True
        )
    q = data().table("quarantine", 200, "received_at")
    st.subheader("Quarantine (latest)")
    st.dataframe(
        q[["received_at", "meter_id", "event_id", "reasons"]] if len(q) else q,
        hide_index=True,
        use_container_width=True,
    )
    f = features()
    if len(f) and "completeness" in f:
        st.plotly_chart(
            fig_layout(
                px.line(
                    f,
                    x="window_start",
                    y="completeness",
                    color="meter_id",
                    title="Window completeness (fraction of expected readings)",
                )
            ),
            use_container_width=True,
        )
    rep = data().lakehouse_report()
    if rep:
        st.subheader("Batch layer (lakehouse build)")
        c = st.columns(4)
        kpi(c[0], "Raw events", f"{rep['raw_rows']:,}")
        kpi(c[1], "Quarantined", f"{rep['validation']['rows_quarantined']:,}")
        kpi(c[2], "Duplicates", f"{rep['windowing']['duplicates']:,}")
        kpi(c[3], "Late dropped", f"{rep['windowing']['late_dropped']:,}")
        comp = pd.DataFrame(list(rep["data_quality"]["completeness"].items()), columns=["field", "completeness"])
        st.plotly_chart(
            fig_layout(
                px.bar(comp, x="field", y="completeness", range_y=[0.97, 1.0], title="Field completeness (raw)")
            ),
            use_container_width=True,
        )
    st.subheader("Data drift (latest)")
    dr = s.get("drift_top") or []
    if dr:
        st.dataframe(
            pd.DataFrame(dr)[["feature", "psi", "ks_stat", "js_divergence", "ref_mean", "cur_mean", "status"]],
            hide_index=True,
            use_container_width=True,
        )


def page_model(d: pd.DataFrame) -> None:
    st.title("🧠 Model Monitoring")
    b = bundle()
    if b is None:
        st.warning("No trained model — run `make train`.")
        return
    t = b.metrics.get("test", {})
    cc, rr = t.get("classification_calibrated", {}), t.get("regression", {})
    c = st.columns(6)
    kpi(c[0], "Model", b.classifier_name, b.version)
    kpi(c[1], "PR-AUC (hold-out)", f"{cc.get('pr_auc', float('nan')):.3f}")
    kpi(c[2], "ROC-AUC", f"{cc.get('roc_auc', float('nan')):.3f}")
    kpi(c[3], "ECE", f"{cc.get('ece', float('nan')):.3f}", f"calibration: {b.calibration_method}")
    kpi(c[4], "MAE (kW)", f"{rr.get('mae', float('nan')):.3f}", f"MASE {rr.get('mase_vs_persistence', 0):.2f}")
    aci = t.get("interval_adaptive_conformal", {})
    kpi(c[5], "Interval coverage", f"{aci.get('coverage', float('nan')):.1%}", "ACI, target 90%")
    s = data().system()
    op = s.get("online_performance", {})
    st.subheader("Online performance (delayed labels)")
    if op.get("n", 0) >= 20:
        c = st.columns(5)
        kpi(c[0], "Resolved predictions", f"{op['n']:,}")
        kpi(c[1], "Online Brier", f"{op['classification']['brier']:.3f}")
        kpi(c[2], "Online ECE", f"{op['classification']['ece']:.3f}")
        kpi(c[3], "Online MAE", f"{op['regression']['mae']:.3f}")
        kpi(c[4], "Online coverage", f"{op['interval_coverage']:.1%}")
        p = predictions()
        pr = p[p["y_peak"].notna()]
        if len(pr) > 50:
            bins = np.linspace(0, 1, 11)
            pr = pr.assign(bin=pd.cut(pr["peak_probability"], bins, include_lowest=True))
            rel = (
                pr.groupby("bin", observed=True)
                .agg(conf=("peak_probability", "mean"), acc=("y_peak", "mean"), n=("y_peak", "size"))
                .reset_index()
            )
            fig = go.Figure(
                [
                    go.Scatter(x=[0, 1], y=[0, 1], line={"dash": "dash", "color": "grey"}, name="perfect"),
                    go.Scatter(x=rel["conf"], y=rel["acc"], mode="lines+markers", name="online"),
                ]
            )
            fig.update_layout(title="Online reliability diagram", xaxis_title="predicted", yaxis_title="observed")
            st.plotly_chart(fig_layout(fig, 320), use_container_width=True)
    else:
        st.info("Waiting for delayed labels (each prediction resolves after its 60-minute horizon).")
    c = st.columns(3)
    kpi(c[0], "Drift status", s.get("drift_status", "n/a"), "importance-weighted, null-calibrated")
    kpi(c[1], "Concept-drift alarms", str(s.get("concept_drift_alarms", 0)), "Page-Hinkley (calibrated λ)")
    a = s.get("aci_alpha_t")
    kpi(c[2], "ACI α_t", f"{a:.3f}" if a is not None else "n/a", "adaptive miscoverage level")
    st.subheader("Registry")
    st.dataframe(pd.DataFrame(data().registry()), hide_index=True, use_container_width=True)
    for name in ("model_comparison", "reliability_diagram", "conformal_coverage_over_time", "drift_timeline"):
        p = data().figure(name)
        if p:
            st.image(str(p))


def page_history(d: pd.DataFrame) -> None:
    st.title("🗂️ Decision History & Audit")
    if d.empty:
        return empty_state()
    c = st.columns(4)
    meters = c[0].multiselect("Meter", sorted(d["meter_id"].unique()))
    actions = c[1].multiselect("Action", sorted(d["action"].unique()))
    levels = c[2].multiselect("Risk level", ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
    text = c[3].text_input("Search reasoning")
    q = d.copy()
    if meters:
        q = q[q["meter_id"].isin(meters)]
    if actions:
        q = q[q["action"].isin(actions)]
    if levels:
        q = q[q["risk_level"].isin(levels)]
    if text:
        q = q[q["record"].map(lambda r: text.lower() in " ".join(r.get("reasoning", [])).lower())]
    st.caption(f"{len(q):,} decisions")
    cols = [
        "decision_id",
        "window_start",
        "meter_id",
        "decision",
        "action",
        "risk_score",
        "confidence",
        "model_version",
        "policy_version",
        "feature_version",
    ]
    st.dataframe(q[cols].sort_values("window_start", ascending=False), hide_index=True, use_container_width=True)
    did = st.text_input("Decision ID → full reproducible record")
    if did:
        rec = data().repo.get_decision(did.strip())
        if rec:
            st.json(rec)
            st.markdown("**Audit trail (hash-chained)**")
            st.json(data().repo.audit_trail(did.strip()))
        else:
            st.error("not found")
    if st.button("Verify audit chain integrity"):
        st.json(data().repo.verify_audit_chain())


def page_observability(d: pd.DataFrame) -> None:
    st.title("🛰️ Observability")
    s = data().system()
    if not s:
        return empty_state()
    cnt = s.get("counters", {})
    total = max(cnt.get("events_in", 0), 1)
    c = st.columns(6)
    kpi(
        c[0],
        "System health",
        "HEALTHY" if s.get("db_healthy", True) else "DEGRADED",
        f"uptime {s.get('uptime_s', 0):.0f}s",
    )
    kpi(c[1], "Pipeline errors", str(cnt.get("errors", 0)), f"{cnt.get('errors', 0) / total:.3%} of events")
    kpi(c[2], "Spooled writes", str(cnt.get("spooled", 0)), "DB outage buffer")
    kpi(c[3], "Throughput", f"{s.get('events_per_sec_10s', 0):.1f} ev/s")
    lat = s.get("latency", {})
    w2d = lat.get("stream.window_to_decision_ms", {})
    kpi(c[4], "Window→decision p95", f"{w2d.get('p95_ms', 0):.0f} ms")
    kpi(c[5], "Active anomalies", str(int(d.tail(100)["is_anomalous"].sum()) if len(d) else 0), "last 100 windows")
    st.subheader("Raw snapshot")
    st.code(
        json.dumps(
            {
                k: s[k]
                for k in ("counters", "drift_status", "concept_drift_alarms", "model_version", "timestamp")
                if k in s
            },
            indent=2,
        ),
        language="json",
    )
    perf = data().result("performance_benchmark")
    if perf:
        st.subheader("Benchmark (scripts/benchmark.py)")
        st.json({k: perf[k] for k in ("hardware", "event_ingestion", "model_inference", "api_latency") if k in perf})


PAGES = {
    "☀️ Today": page_today,
    "📊 Executive Overview": page_overview,
    "⚡ Real-Time Monitoring": page_realtime,
    "🔍 Explainability": page_explain,
    "📈 Analytics": page_analytics,
    "🧪 Data Quality": page_dq,
    "🧠 Model Monitoring": page_model,
    "🗂️ Decision History": page_history,
    "🛰️ Observability": page_observability,
}


def main() -> None:
    st.sidebar.markdown("## ⚡ Decision Engine")
    st.sidebar.caption("Explainable real-time decision intelligence")
    choice = st.sidebar.radio("View", list(PAGES), label_visibility="collapsed")
    auto = st.sidebar.toggle("Auto-refresh", value=False)
    if st.sidebar.button("Refresh now"):
        st.cache_data.clear()
    b = bundle()
    if b is not None:
        st.sidebar.markdown(f"**Model** `{b.version}`  \n{b.classifier_name} · {len(b.feature_names)} features")
    PAGES[choice](decisions())
    if auto:
        import time

        time.sleep(get_config().core["dashboard"]["refresh_seconds"])
        st.cache_data.clear()
        st.rerun()


main()
