import numpy as np

from decision_engine.validation import RecordValidator, validate_frame

GOOD = {
    "event_id": "e1",
    "meter_id": "m1",
    "event_time": "2026-01-01T00:00:00Z",
    "schema_version": "1.0",
    "global_active_power": 1.2,
    "global_reactive_power": 0.1,
    "voltage": 238.0,
    "global_intensity": 5.0,
    "sub_metering_1": 0.0,
    "sub_metering_2": 1.0,
    "sub_metering_3": 10.0,
}


def test_valid_record():
    assert RecordValidator().validate(GOOD).status == "valid"


def test_range_violation_quarantined():
    r = RecordValidator().validate({**GOOD, "voltage": 0.0})
    assert r.status == "invalid" and "range:voltage" in r.errors


def test_missing_required_and_schema_version():
    r = RecordValidator().validate({**GOOD, "meter_id": None, "schema_version": "9.9"})
    assert not r.accepted
    assert any(e.startswith("missing_required") for e in r.errors)
    assert any(e.startswith("unsupported_schema_version") for e in r.errors)


def test_single_missing_field_is_warning_many_is_invalid():
    v = RecordValidator()
    assert v.validate({**GOOD, "voltage": None}).status == "warning"
    many = {**GOOD, **dict.fromkeys(("voltage", "global_intensity", "sub_metering_1", "sub_metering_2"))}
    assert v.validate(many).status == "invalid"


def test_physical_consistency_rule():
    r = RecordValidator().validate({**GOOD, "global_active_power": 0.2, "sub_metering_3": 100.0})
    assert "consistency:sub_metering_exceeds_total" in r.errors


def test_future_event_rejected():
    r = RecordValidator().validate(
        {**GOOD, "event_time": "2099-01-01T00:00:00Z", "ingest_time": "2026-01-01T00:00:00Z"}
    )
    assert "event_time_in_future" in r.errors


def test_unknown_field_is_warning_not_crash():
    r = RecordValidator().validate({**GOOD, "new_sensor_field": 3})
    assert r.status == "warning"


def test_streaming_and_batch_contracts_agree(small_events):
    events, _ = small_events
    _, quarantine, rep = validate_frame(events)
    stream_ok = np.array([RecordValidator().validate(r).accepted for r in events.to_dict("records")])
    batch_ok = ~events.index.isin(quarantine.index)
    assert (stream_ok == batch_ok).all()
    assert rep["rows_quarantined"] == int((~stream_ok).sum())
