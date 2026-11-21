import numpy as np
import pandas as pd

from decision_engine.preprocessing.windowing import AGG_COLUMNS, StreamingWindower, batch_windows, stream_windows
from decision_engine.validation import validate_frame


def _ev(eid, minute, p=1.0, meter="m"):
    return {
        "event_id": eid,
        "meter_id": meter,
        "event_time": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=minute),
        "global_active_power": p,
        "global_reactive_power": 0.1,
        "voltage": 240.0,
        "global_intensity": 4.0,
        "sub_metering_1": 0.0,
        "sub_metering_2": 0.0,
        "sub_metering_3": 0.0,
    }


def test_batch_and_stream_windows_are_identical(small_events):
    events, _ = small_events
    valid, _, _ = validate_frame(events)
    b, _ = batch_windows(valid, 5, 10)
    s = stream_windows(valid.to_dict("records"), 5, 10)
    key = ["meter_id", "window_start"]
    b, s = b.sort_values(key).reset_index(drop=True), s.sort_values(key).reset_index(drop=True)
    assert len(b) == len(s)
    for c in AGG_COLUMNS:
        assert np.allclose(b[c].astype(float), s[c].astype(float), equal_nan=True, atol=1e-9), c


def test_watermark_late_and_duplicate_handling():
    w = StreamingWindower(5, 10)
    emitted = []
    for i in range(30):
        emitted += w.add(_ev(f"e{i}", i))[1]
    assert w.add(_ev("e3", 3))[0] == "duplicate"
    # window [0,5) was emitted once watermark (29-10=19) passed 5 -> event at minute 1 is late
    assert w.add(_ev("late", 1))[0] == "late"
    assert w.late_dropped == 1 and w.duplicates == 1
    assert [e["window_start"].minute for e in emitted][:3] == [0, 5, 10]


def test_gap_windows_emitted_as_empty():
    w = StreamingWindower(5, 0)
    out = []
    for m in (0, 1, 2, 30):
        out += w.add(_ev(f"g{m}", m))[1]
    counts = [r["event_count"] for r in out]
    assert counts[0] == 3 and all(c == 0 for c in counts[1:])
    assert np.isnan(out[1]["power_mean"])


def test_aggregates_correct():
    w = StreamingWindower(5, 0)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
        w.add(_ev(f"a{i}", i, p))
    row = w.add(_ev("b", 6, 1.0))[1][0]
    assert row["power_mean"] == 3.0 and row["power_max"] == 5.0
    assert abs(row["power_std"] - np.std([1, 2, 3, 4, 5], ddof=1)) < 1e-12
