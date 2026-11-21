import os

import pandas as pd
import pytest

from decision_engine.cache import MemoryCache
from decision_engine.pipeline import DecisionService, StreamProcessor
from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator
from decision_engine.streaming import BusUnavailableError, InMemoryBus, KafkaBus

pytestmark = pytest.mark.integration


def _events(workspace, sim_config, n):
    win = workspace["lakehouse"].read("processed", "windows")
    start = win["window_start"].max() + pd.Timedelta(minutes=5)
    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    return list(gen.stream(start.to_pydatetime(), max_events=n, realtime=False)), win


def test_bus_pipeline_produces_decisions(cfg, bundle, workspace, sim_config):
    events, win = _events(workspace, sim_config, 600)
    bus = InMemoryBus()
    topics = cfg.streaming["bus"]["topics"]
    for e in events:
        bus.publish(topics["raw"], e, key=e["meter_id"])
    proc = StreamProcessor(
        cfg, DecisionService(cfg, bundle, explain=False), None, MemoryCache(), bus=bus, warm_windows=win
    )
    n = proc.run_bus(max_events=len(events))
    assert n == len(events)
    assert proc.counters["decisions"] > 0
    assert bus.published[topics["decisions"]] == proc.counters["decisions"]
    assert proc.counters["errors"] == 0


def test_delayed_labels_resolve(cfg, bundle, workspace, sim_config):
    events, win = _events(workspace, sim_config, 3 * 5 * 30)  # ~30 windows per meter
    proc = StreamProcessor(cfg, DecisionService(cfg, bundle, explain=False), None, MemoryCache(), warm_windows=win)
    proc.run_records(events)
    assert len(proc.perf.resolved) > 0  # horizon elapsed -> ground truth joined back
    r = proc.perf.resolved[0]
    assert r.y_peak in (0, 1) and r.y_future_kw > 0


def test_kafka_unavailable_raises_cleanly():
    with pytest.raises(BusUnavailableError):
        KafkaBus("localhost:1", connect_timeout=1.0)


@pytest.mark.kafka
@pytest.mark.skipif(not os.getenv("KAFKA_BOOTSTRAP_SERVERS"), reason="requires a running Kafka/Redpanda")
def test_kafka_roundtrip():  # pragma: no cover - exercised in docker / CI with a broker
    bus = KafkaBus(os.environ["KAFKA_BOOTSTRAP_SERVERS"], group_id="test-roundtrip")
    bus.publish("test.roundtrip", {"x": 1}, key="k")
    bus.flush()
    for msg in bus.consume(["test.roundtrip"], timeout=5):
        if msg is not None:
            assert msg == {"x": 1}
            break
    bus.close()
