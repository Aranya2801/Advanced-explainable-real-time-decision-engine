"""Controlled failure scenarios: the system must degrade gracefully, never silently."""

import numpy as np
import pandas as pd
import pytest

from decision_engine.cache import MemoryCache, build_cache
from decision_engine.database import Repository
from decision_engine.pipeline import DecisionService, StreamProcessor
from decision_engine.schemas import Action
from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator

pytestmark = pytest.mark.integration


class FlakyRepo:
    """Delegates to a real repo but fails while ``down`` is True (simulated DB outage)."""

    def __init__(self, real):
        self.real, self.down = real, False

    def __getattr__(self, name):
        attr = getattr(self.real, name)
        if callable(attr):

            def wrapper(*a, **k):
                if self.down:
                    raise ConnectionError("database unavailable")
                return attr(*a, **k)

            return wrapper
        return attr


def _stream(workspace, sim_config, n):
    win = workspace["lakehouse"].read("processed", "windows")
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    start = win["window_start"].max() + pd.Timedelta(minutes=5)
    return list(gen.stream(start.to_pydatetime(), max_events=n, realtime=False)), win


def test_database_outage_spools_and_recovers(cfg, bundle, workspace, sim_config, tmp_path):
    real = Repository(f"sqlite:///{(tmp_path / 'f.db').as_posix()}")
    real.create_all()
    repo = FlakyRepo(real)
    events, win = _stream(workspace, sim_config, 300)
    proc = StreamProcessor(
        cfg,
        DecisionService(cfg, bundle, explain=False),
        repo,
        MemoryCache(),
        warm_windows=win,
        spool_dir=tmp_path / "spool",
    )
    repo.down = True
    proc.run_records(events[:150])
    assert proc.counters["spooled"] > 0 and not proc.db_healthy
    assert (tmp_path / "spool" / "decision.jsonl").exists()
    n_spooled = len((tmp_path / "spool" / "decision.jsonl").read_text().splitlines())
    repo.down = False
    proc.run_records(events[150:])
    assert proc.db_healthy
    assert real.counts()["decisions"] >= n_spooled  # spooled decisions replayed, none lost
    assert real.verify_audit_chain()["valid"]


def test_model_unavailable_abstains(cfg, workspace):
    row = workspace["table"].iloc[-1].to_dict()
    d = DecisionService(cfg, None).decide(row)
    assert d.recommended_action == Action.HOLD_FOR_REVIEW and d.model_version == "unavailable"


def test_missing_features_lead_to_abstention(cfg, bundle, workspace):
    row = workspace["table"].dropna(subset=["power_lag_2016"]).iloc[-1].to_dict()
    row.update(dict.fromkeys(list(row)[2:30]))
    row["completeness"] = 0.2
    d = DecisionService(cfg, bundle).decide(row, commit=False)
    assert d.recommended_action == Action.HOLD_FOR_REVIEW
    assert np.isfinite(d.prediction.peak_probability)


def test_schema_change_is_quarantined(cfg, bundle, workspace, sim_config):
    events, win = _stream(workspace, sim_config, 20)
    proc = StreamProcessor(cfg, DecisionService(cfg, bundle, explain=False), None, MemoryCache(), warm_windows=win)
    bad = {**events[0], "event_id": "v2", "schema_version": "2.0"}
    renamed = {k: v for k, v in events[1].items() if k != "global_active_power"} | {
        "event_id": "ren",
        "active_power_kw": 1.0,
    }
    proc.process_event(bad)
    proc.process_event(renamed)
    assert proc.counters["quarantined"] == 1  # unsupported version
    assert proc.counters["warning"] == 1  # unknown field + one missing measurement -> accepted w/ warning


def test_extreme_values_bounded(cfg, bundle, workspace):
    row = workspace["table"].dropna(subset=["power_lag_2016"]).iloc[-1].to_dict()
    row.update({"power_mean": 1e4, "power_max": 1e5, "intensity_mean": 1e4})
    d = DecisionService(cfg, bundle).decide(row, commit=False)
    assert 0 <= d.prediction.peak_probability <= 1 and np.isfinite(d.prediction.forecast_kw)
    assert d.anomaly_score > 0.9


def test_redis_unavailable_falls_back_to_memory():
    assert isinstance(build_cache("redis://localhost:1/0"), MemoryCache)


def test_processor_survives_malformed_event(cfg, bundle):
    proc = StreamProcessor(cfg, DecisionService(cfg, bundle), None, MemoryCache())
    assert proc.process_event({"event_id": "x", "meter_id": "m", "event_time": "not-a-date"}) == []
    assert proc.counters["quarantined"] == 1
