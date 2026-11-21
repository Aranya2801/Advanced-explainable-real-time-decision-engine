"""Dashboard data access (read-only). All numbers shown come from the DB / artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from decision_engine.config import AppConfig
from decision_engine.database.repository import Repository
from decision_engine.models.bundle import ModelBundle
from decision_engine.models.registry import ModelRegistry


class DashboardData:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.repo = Repository(cfg.settings.database_url)
        self.repo.create_all()
        self.results = cfg.path("results_dir")

    def bundle(self) -> ModelBundle | None:
        return ModelRegistry(self.cfg.path("models_dir")).load_champion()

    def registry(self) -> list[dict[str, Any]]:
        return ModelRegistry(self.cfg.path("models_dir")).versions()

    def decisions(self, limit: int = 5000) -> pd.DataFrame:
        df = self.repo.frame("decisions", limit=limit, order_col="window_start")
        if len(df):
            df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("window_start") if len(df) else df

    def predictions(self, limit: int = 5000) -> pd.DataFrame:
        df = self.repo.frame("predictions", limit=limit, order_col="window_start")
        if len(df):
            df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
        return df.sort_values("window_start") if len(df) else df

    def features(self, limit: int = 5000) -> pd.DataFrame:
        df = self.repo.frame("features", limit=limit, order_col="window_start")
        if not len(df):
            return df
        vals = pd.json_normalize(df["values"])
        out = pd.concat([df[["meter_id", "window_start"]].reset_index(drop=True), vals], axis=1)
        out["window_start"] = pd.to_datetime(out["window_start"], utc=True)
        return out.sort_values("window_start")

    def table(self, name: str, limit: int = 1000, order: str | None = None) -> pd.DataFrame:
        return self.repo.frame(name, limit=limit, order_col=order)

    def system(self) -> dict[str, Any]:
        return self.repo.latest_system_snapshot() or {}

    def result(self, name: str) -> dict[str, Any]:
        p = self.results / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def lakehouse_report(self) -> dict[str, Any]:
        p = self.cfg.path("data_dir") / "build_report.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def figure(self, name: str) -> Path | None:
        p = self.results / "figures" / f"{name}.png"
        return p if p.exists() else None
