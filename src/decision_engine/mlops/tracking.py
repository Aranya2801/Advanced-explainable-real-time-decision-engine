"""Experiment tracking: MLflow when installed, a local JSON run store otherwise.

Both backends record the same information (params, metrics, tags with dataset /
feature / config versions, artifacts), so experiments stay reproducible either way.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decision_engine.config import PROJECT_ROOT
from decision_engine.utils.logging import get_logger

log = get_logger(__name__)

try:  # optional dependency
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore[assignment]


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, int | float) and v == v:  # drop NaN
            out[key] = float(v)
    return out


class ExperimentTracker:
    def __init__(self, experiment: str, tracking_uri: str | None = None, enabled: bool = True) -> None:
        self.experiment = experiment
        self.use_mlflow = bool(mlflow) and enabled and os.getenv("DISABLE_MLFLOW", "0") != "1"
        self.local_root = PROJECT_ROOT / "artifacts" / "runs"
        self.run_id: str | None = None
        self._local: dict[str, Any] = {}
        if self.use_mlflow:
            uri = tracking_uri or f"sqlite:///{(PROJECT_ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
            if uri.startswith("sqlite:///"):
                Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[ExperimentTracker]:
        if self.use_mlflow:
            with mlflow.start_run(run_name=name, tags=tags) as r:
                self.run_id = r.info.run_id
                yield self
        else:
            self.run_id = uuid.uuid4().hex[:12]
            self._local = {
                "run_id": self.run_id,
                "name": name,
                "experiment": self.experiment,
                "started": datetime.now(UTC).isoformat(),
                "tags": tags or {},
                "params": {},
                "metrics": {},
                "artifacts": [],
            }
            try:
                yield self
            finally:
                d = self.local_root / self.run_id
                d.mkdir(parents=True, exist_ok=True)
                (d / "run.json").write_text(json.dumps(self._local, indent=2, default=str))

    def log_params(self, params: dict[str, Any]) -> None:
        flat = {k: str(v)[:500] for k, v in params.items()}
        if self.use_mlflow:
            mlflow.log_params(flat)
        else:
            self._local["params"].update(flat)

    def log_metrics(self, metrics: dict[str, Any], prefix: str = "") -> None:
        flat = _flatten(metrics, prefix)
        if self.use_mlflow:
            mlflow.log_metrics({k.replace("|", "_"): v for k, v in flat.items()})
        else:
            self._local["metrics"].update(flat)

    def log_artifact(self, path: Path) -> None:
        if self.use_mlflow:
            mlflow.log_artifact(str(path))
        else:
            assert self.run_id is not None
            dest = self.local_root / self.run_id / "artifacts"
            dest.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                shutil.copy2(path, dest / path.name)
            self._local["artifacts"].append(str(path))

    def set_tags(self, tags: dict[str, str]) -> None:
        if self.use_mlflow:
            mlflow.set_tags(tags)
        else:
            self._local["tags"].update(tags)
