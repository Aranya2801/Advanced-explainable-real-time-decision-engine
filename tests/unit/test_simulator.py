import pandas as pd

from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator


def test_deterministic_given_seed(sim_config):
    a, _ = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config)).generate_history(1)
    b, _ = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config)).generate_history(1)
    pd.testing.assert_frame_equal(a, b)


def test_physical_consistency_of_clean_signal(sim_config):
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    clean = gen.generate_clean(gen.cfg.start_time, 1440)
    ok = clean[clean["anomaly_type"] != "sensor_error"]
    sub_kw = (ok["sub_metering_1"] + ok["sub_metering_2"] + ok["sub_metering_3"]) * 60 / 1000
    assert (sub_kw <= ok["global_active_power"] + 0.05).mean() > 0.99
    assert ok["voltage"].between(190, 260).mean() > 0.99


def test_stream_pathologies_present(small_events):
    events, truth = small_events
    assert events["event_id"].duplicated().any(), "duplicates expected"
    delay = (pd.to_datetime(events["ingest_time"]) - pd.to_datetime(events["event_time"])).dt.total_seconds()
    assert (delay > 60).any(), "late events expected"
    assert events[["global_active_power", "voltage"]].isna().any().any(), "missing fields expected"
    assert truth["is_anomaly"].sum() > 0
    assert "is_anomaly" not in events.columns, "labels must stay out of band"
    assert pd.to_datetime(events["ingest_time"]).is_monotonic_increasing, "arrival order"


def test_live_stream_bounded(sim_config):
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    recs = list(gen.stream(gen.cfg.start_time, max_events=50, realtime=False))
    assert len(recs) == 50
    assert {"event_id", "meter_id", "event_time", "global_active_power"} <= set(recs[0])
