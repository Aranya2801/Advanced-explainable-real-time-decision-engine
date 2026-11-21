import json

import numpy as np
import pytest

from decision_engine.models.registry import ModelRegistry
from decision_engine.models.training import promote_and_register

pytestmark = pytest.mark.integration


def test_trained_bundle_is_complete(workspace, bundle):
    rep = workspace["result"].report
    t = rep["test"]
    assert 0.5 < t["classification_calibrated"]["roc_auc"] <= 1
    assert t["regression"]["mase_vs_persistence"] < 1.0  # beats persistence
    assert rep["explainability"]["max_additivity_error"] < 1e-3
    assert bundle.drift_thresholds and bundle.ph_lambda and bundle.ph_lambda > 0
    assert bundle.calibration_method in {"none", "sigmoid", "isotonic"}
    assert "anomaly" in rep and rep["anomaly"]["n_anomalous_windows"] > 0


def test_bundle_persistence_roundtrip(workspace, bundle):
    reg = ModelRegistry(workspace["cfg"].path("models_dir"))
    loaded = reg.load_champion()
    X = workspace["result"].split.test.head(50)
    assert np.allclose(loaded.predict_proba(X), bundle.predict_proba(X))
    meta = json.loads((workspace["cfg"].path("models_dir") / bundle.version / "metadata.json").read_text())
    assert meta["feature_version"] == bundle.feature_version and meta["dataset_fingerprint"]


def test_promotion_rejects_worse_candidate(workspace, bundle):
    import copy

    worse = copy.deepcopy(bundle)
    worse.version = "vtest-worse"
    m = copy.deepcopy(bundle.metrics)
    m["test"]["classification_calibrated"]["pr_auc"] -= 0.2
    worse.metrics = m
    promoted = promote_and_register(workspace["cfg"], worse, workspace["result"].split)
    reg = ModelRegistry(workspace["cfg"].path("models_dir"))
    assert promoted is False and reg.champion_version == bundle.version
    assert any(v["version"] == "vtest-worse" and v["status"] == "rejected" for v in reg.versions())
