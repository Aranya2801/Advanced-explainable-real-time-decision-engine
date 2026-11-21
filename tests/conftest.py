"""Shared fixtures.

A *session-scoped, isolated* workspace is created in a temp directory with a reduced
configuration (21 days of data, small models) so tests are fast, deterministic and never
touch the repository's real data / models.
"""

from __future__ import annotations

import os
import shutil
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("DISABLE_MLFLOW", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("LOG_JSON", "false")
os.environ.setdefault("LOG_LEVEL", "WARNING")
warnings.filterwarnings("ignore")

from decision_engine.config import AppConfig, Settings  # noqa: E402


def _make_config(tmp: Path) -> AppConfig:
    cfg_dir = tmp / "config"
    shutil.copytree(ROOT / "config", cfg_dir)
    core = yaml.safe_load((cfg_dir / "config.yaml").read_text())
    for k in ("data_dir", "models_dir", "artifacts_dir", "logs_dir", "results_dir"):
        core["paths"][k] = str(tmp / k)
    core["dataset"]["synthetic_days"] = 21
    core["monitoring"]["reference_sample"] = 1500
    core["monitoring"]["page_hinkley_null_len"] = 300
    (cfg_dir / "config.yaml").write_text(yaml.safe_dump(core))
    mc = yaml.safe_load((cfg_dir / "model_config.yaml").read_text())
    mc["lightgbm"]["n_estimators"] = 80
    mc["champion"]["classifier"] = "lightgbm"
    mc["champion"]["ensemble_members"] = 2
    mc["anomaly"]["isolation_forest"]["n_estimators"] = 50
    mc["anomaly"]["autoencoder"]["max_iter"] = 60
    (cfg_dir / "model_config.yaml").write_text(yaml.safe_dump(mc))
    settings = Settings(DATABASE_URL=f"sqlite:///{(tmp / 'test.db').as_posix()}", DE_CONFIG_DIR=str(cfg_dir))
    return AppConfig(cfg_dir, settings)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Build data + train a small champion once per test session."""
    from decision_engine.ingestion.lakehouse import Lakehouse
    from decision_engine.models.training import train

    tmp = tmp_path_factory.mktemp("ws")
    cfg = _make_config(tmp)
    lh = Lakehouse(cfg)
    lh.ingest_synthetic()
    report = lh.build()
    table = lh.read("features", "features")
    truth = lh.read("simulated", "truth")
    result = train(cfg, table, truth, run_benchmark=False, register=True, version="vtest-1")
    return {
        "cfg": cfg,
        "lakehouse": lh,
        "table": table,
        "truth": truth,
        "result": result,
        "bundle": result.bundle,
        "build_report": report,
        "tmp": tmp,
    }


@pytest.fixture(scope="session")
def cfg(workspace: dict) -> AppConfig:
    return workspace["cfg"]


@pytest.fixture(scope="session")
def bundle(workspace: dict):
    return workspace["bundle"]


@pytest.fixture()
def sim_config() -> dict:
    d = yaml.safe_load((ROOT / "config" / "streaming_config.yaml").read_text())["simulator"]
    return d


@pytest.fixture()
def small_events(sim_config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from decision_engine.simulator import SimulatorConfig, SyntheticEventGenerator

    gen = SyntheticEventGenerator(SimulatorConfig.from_dict(sim_config))
    return gen.generate_history(2)
