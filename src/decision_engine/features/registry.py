"""Feature registry: central definitions + metadata, loaded from ``config/features.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from decision_engine.utils.hashing import dict_fingerprint


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    dtype: str
    source: str
    transformation: str
    meaning: str
    missing_strategy: str
    leakage_risk: str
    version: int
    group: str
    actionable: bool


class FeatureRegistry:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.version: str = spec["feature_set_version"]
        self.definitions: dict[str, FeatureDefinition] = {}
        for f in spec["features"]:
            d = FeatureDefinition(
                name=f["name"],
                dtype=f["dtype"],
                source=f["source"],
                transformation=f["transformation"],
                meaning=f["meaning"],
                missing_strategy=str(f["missing_strategy"]),
                leakage_risk=f["leakage_risk"],
                version=int(f["version"]),
                group=f["group"],
                actionable=bool(f["actionable"]),
            )
            if d.name in self.definitions:
                raise ValueError(f"Duplicate feature definition: {d.name}")
            if d.leakage_risk == "high":
                raise ValueError(f"Feature {d.name} has high leakage risk and is not allowed")
            self.definitions[d.name] = d
        self.ablation_sets: dict[str, list[str]] = spec.get("ablation_sets", {})

    def names(self, groups: tuple[str, ...] = ("base",)) -> list[str]:
        return [n for n, d in self.definitions.items() if d.group in groups]

    def meaning(self, name: str) -> str:
        d = self.definitions.get(name)
        return d.meaning if d else name

    def actionable(self) -> list[str]:
        return [n for n, d in self.definitions.items() if d.actionable]

    @property
    def fingerprint(self) -> str:
        """Feature version = semantic version + content hash of the definitions."""
        return f"{self.version}+{dict_fingerprint(self.spec['features'])}"

    def assert_matches(self, df: pd.DataFrame, groups: tuple[str, ...] = ("base", "auxiliary")) -> None:
        produced = set(df.columns) - {"meter_id", "window_start"}
        expected = set(self.names(groups))
        missing, extra = expected - produced, produced - expected
        if missing or extra:
            raise ValueError(f"Feature registry mismatch. missing={sorted(missing)} undeclared={sorted(extra)}")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([d.__dict__ for d in self.definitions.values()])
