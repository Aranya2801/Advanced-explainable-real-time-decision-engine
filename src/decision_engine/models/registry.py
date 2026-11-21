"""File-based model registry with evidence-based promotion.

MLflow's registry is used when available (see ``mlops.tracking``); this local registry is
the source of truth for the serving layer so the system runs without an MLflow server.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decision_engine.models.bundle import ModelBundle


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = root / "registry.json"

    def _read(self) -> dict[str, Any]:
        if self.index_path.exists():
            data: dict[str, Any] = json.loads(self.index_path.read_text())
            return data
        return {"champion": None, "versions": []}

    def _write(self, data: dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(data, indent=2, default=str))

    def register(self, bundle: ModelBundle, status: str, reason: str) -> None:
        data = self._read()
        data["versions"].append(
            {
                "version": bundle.version,
                "registered_at": datetime.now(UTC).isoformat(),
                "classifier": bundle.classifier_name,
                "status": status,
                "reason": reason,
                "feature_version": bundle.feature_version,
                "dataset_fingerprint": bundle.dataset_fingerprint,
                "test_metrics": bundle.metrics.get("test", {}),
            }
        )
        if status == "champion":
            for v in data["versions"]:
                if v["version"] != bundle.version and v["status"] == "champion":
                    v["status"] = "archived"
            data["champion"] = bundle.version
        self._write(data)

    @property
    def champion_version(self) -> str | None:
        v = self._read().get("champion")
        return str(v) if v else None

    def load_champion(self) -> ModelBundle | None:
        v = self.champion_version
        if not v or not (self.root / v / "bundle.joblib").exists():
            return None
        return ModelBundle.load(self.root / v)

    def versions(self) -> list[dict[str, Any]]:
        versions: list[dict[str, Any]] = self._read()["versions"]
        return versions
