"""Event -> processing -> features -> prediction -> explanation -> decision -> storage -> API/dashboard."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from decision_engine.api.app import create_app
from decision_engine.api.state import AppState
from decision_engine.cache import MemoryCache
from decision_engine.database import Repository
from decision_engine.pipeline import DecisionService, StreamProcessor
from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator

pytestmark = pytest.mark.e2e


def test_full_flow(cfg, bundle, workspace, sim_config, tmp_path):
    repo = Repository(f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}")
    repo.create_all()
    cache = MemoryCache()
    win = workspace["lakehouse"].read("processed", "windows")
    svc = DecisionService(cfg, bundle)
    proc = StreamProcessor(cfg, svc, repo, cache, warm_windows=win, spool_dir=tmp_path / "spool")
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    start = win["window_start"].max() + pd.Timedelta(minutes=5)
    events = list(gen.stream(start.to_pydatetime(), max_events=3 * 5 * 16, realtime=False))
    proc.run_records(events)

    counts = repo.counts()
    assert counts["events"] > 0 and counts["decisions"] == proc.counters["decisions"] > 0
    assert counts["audit_logs"] == counts["decisions"]
    assert repo.verify_audit_chain()["valid"]
    assert repo.latest_system_snapshot()["counters"]["events_in"] == len(events)

    # API serves what the stream produced, using online features from the shared cache
    client = TestClient(create_app(AppState(cfg, repo, cache, bundle, svc)))
    meter = events[0]["meter_id"]
    d = client.post("/api/v1/decision", json={"meter_id": meter}).json()
    assert d["meter_id"] == meter and d["top_factors"] and d["reasoning"]
    listed = client.get(f"/api/v1/decisions?meter_id={meter}&limit=5").json()
    assert listed and listed[0]["meter_id"] == meter

    # dashboard data layer reads the same store
    from decision_engine.config import AppConfig, Settings
    from decision_engine.dashboard.data import DashboardData

    dcfg = AppConfig(cfg.config_dir, Settings(DATABASE_URL=repo.url, DE_CONFIG_DIR=str(cfg.config_dir)))
    dd = DashboardData(dcfg)
    assert len(dd.decisions()) == counts["decisions"]
    assert len(dd.features()) > 0 and dd.system()["counters"]["windows"] > 0
