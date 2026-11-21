import pytest
from sqlalchemy import update

from decision_engine.database import Repository
from decision_engine.database.models import AuditLogRow
from decision_engine.pipeline import DecisionService

pytestmark = pytest.mark.integration


@pytest.fixture()
def repo(tmp_path):
    r = Repository(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    r.create_all()
    return r


def _decision(cfg, bundle, workspace):
    row = workspace["table"].dropna(subset=["power_lag_2016"]).iloc[-1].to_dict()
    return DecisionService(cfg, bundle).decide(row, commit=False)


def test_decision_roundtrip_and_audit(cfg, bundle, workspace, repo):
    d = _decision(cfg, bundle, workspace)
    repo.save_decision(d)
    rec = repo.get_decision(d.decision_id)
    assert rec["recommended_action"] == d.recommended_action.value
    assert rec["model_version"] == bundle.version and rec["policy_version"] == cfg.policy["policy_version"]
    assert rec["features"].keys() == d.features.keys()  # inputs stored -> reproducible
    assert repo.counts()["decisions"] == 1
    assert repo.latest_features(d.meter_id) is not None
    assert repo.audit_trail(d.decision_id)[0]["action"] == "DECISION_MADE"


def test_audit_chain_detects_tampering(cfg, bundle, workspace, repo):
    for _ in range(3):
        repo.save_decision(_decision(cfg, bundle, workspace))
    assert repo.verify_audit_chain() == {"valid": True, "checked": 3}
    with repo.session() as s:
        s.execute(update(AuditLogRow).where(AuditLogRow.id == 2).values(details={"action": "FORGED"}))
    res = repo.verify_audit_chain()
    assert res["valid"] is False and res["broken_at_id"] == 2


def test_reproducibility_from_stored_inputs(cfg, bundle, workspace, repo):
    """Re-running the stored inputs through the same model + policy reproduces the decision."""
    d = _decision(cfg, bundle, workspace)
    repo.save_decision(d)
    rec = repo.get_decision(d.decision_id)
    again = DecisionService(cfg, bundle).decide(
        {
            **rec["features"],
            "meter_id": rec["meter_id"],
            "window_start": rec["window_start"],
            "completeness": rec["data_quality"]["completeness"],
        },
        commit=False,
    )
    assert again.recommended_action.value == rec["recommended_action"]
    assert abs(again.prediction.peak_probability - rec["prediction"]["peak_probability"]) < 1e-6


def test_event_idempotency(repo):
    e = {"event_id": "x1", "meter_id": "m", "event_time": "2026-01-01T00:00:00Z", "global_active_power": 1.0}
    repo.save_events([e, e])
    repo.save_events([e])
    assert repo.counts()["events"] == 1
