import pandas as pd
import pytest
from fastapi.testclient import TestClient

from decision_engine.api.app import create_app
from decision_engine.api.state import AppState
from decision_engine.cache import MemoryCache
from decision_engine.database import Repository
from decision_engine.pipeline import DecisionService, StreamProcessor

pytestmark = pytest.mark.integration


@pytest.fixture()
def client(cfg, bundle, tmp_path):
    repo = Repository(f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    repo.create_all()
    svc = DecisionService(cfg, bundle)
    cache = MemoryCache()
    proc = StreamProcessor(cfg, svc, repo, cache)
    state = AppState(cfg, repo, cache, bundle, svc, None, proc)
    return TestClient(create_app(state))


@pytest.fixture()
def features(workspace, bundle):
    row = workspace["table"].dropna(subset=["power_lag_2016"]).iloc[-1]
    return {k: (None if pd.isna(row[k]) else float(row[k])) for k in bundle.feature_names}


def test_health_and_request_id(client):
    r = client.get("/api/v1/health", headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.headers["X-Request-ID"] == "abc123" and "X-Response-Time-ms" in r.headers


def test_predict_decision_explain(client, features):
    body = {"meter_id": "meter-001", "features": features}
    p = client.post("/api/v1/predict", json=body).json()
    assert 0 <= p["peak_probability"] <= 1 and p["interval_low_kw"] <= p["forecast_kw"] <= p["interval_high_kw"]
    d = client.post("/api/v1/decision", json={**body, "persist": True}).json()
    for k in (
        "decision",
        "risk_score",
        "confidence",
        "recommended_action",
        "reasoning",
        "top_factors",
        "counterfactuals",
        "historical_evidence",
        "model_version",
        "policy_version",
        "timestamp",
    ):
        assert k in d
    e = client.post("/api/v1/explain", json=body).json()
    assert e["additivity_error"] < 1e-3
    assert abs(e["base_value"] + sum(e["local_shap"].values()) - e["raw_output"]) < 1e-3
    detail = client.get(f"/api/v1/decisions/{d['decision_id']}").json()
    assert detail["decision"]["decision_id"] == d["decision_id"] and detail["audit_trail"]
    assert client.get("/api/v1/audit/verify").json()["valid"] is True


def test_validation_errors(client):
    assert client.post("/api/v1/decision", json={"meter_id": ""}).status_code == 422
    assert client.post("/api/v1/decision", json={"meter_id": "unknown-meter"}).status_code == 404
    assert client.post("/api/v1/decision", json={"meter_id": "m", "features": {"x": 1.0}}).status_code == 422


def test_model_endpoints(client):
    info = client.get("/api/v1/model/info").json()
    assert info["n_features"] == len(info["feature_names"]) and info["registry"]
    perf = client.get("/api/v1/model/performance").json()
    assert "classification_calibrated" in perf["offline_test"]
    assert client.get("/api/v1/drift").status_code == 200
    assert client.get("/metrics").status_code == 200 and "api_requests_total" in client.get("/metrics").text


def test_event_ingestion_embedded(client, workspace, sim_config):
    from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator

    win = workspace["lakehouse"].read("processed", "windows")
    start = win["window_start"].max() + pd.Timedelta(minutes=5)
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    events = list(gen.stream(start.to_pydatetime(), max_events=120, realtime=False))
    r = client.post("/api/v1/events", json={"events": events})
    assert r.status_code == 202
    assert r.json()["accepted"] + r.json()["quarantined"] == 120
    assert client.get("/api/v1/events?limit=10").status_code == 200
    assert client.get("/api/v1/stream/status").json()["counters"]["events_in"] == 120


def test_api_key_and_rate_limit(cfg, bundle, tmp_path, features, monkeypatch):
    monkeypatch.setattr(cfg.settings, "api_key", "s3cret-test-key")
    state = AppState(cfg, None, MemoryCache(), bundle, DecisionService(cfg, bundle))
    c = TestClient(create_app(state))
    body = {"meter_id": "m", "features": features, "explain": False}
    assert c.post("/api/v1/predict", json=body).status_code == 401
    assert c.post("/api/v1/predict", json=body, headers={"X-API-Key": "s3cret-test-key"}).status_code == 200
    monkeypatch.setattr(cfg.settings, "api_key", None)
    cfg.core["api"]["rate_limit_per_minute"] = 3
    try:
        c2 = TestClient(create_app(state))
        codes = [c2.get("/api/v1/model/info").status_code for _ in range(6)]
        assert 429 in codes
    finally:
        cfg.core["api"]["rate_limit_per_minute"] = 600
