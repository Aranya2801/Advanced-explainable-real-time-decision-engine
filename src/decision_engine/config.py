"""Configuration management.

Two sources, deliberately separated:

* **YAML files** in ``config/`` hold *behaviour* (windowing, models, policy, thresholds).
  They are versioned in git and hashed into every model / decision record.
* **Environment variables** hold *infrastructure and secrets* (DB URL, Kafka brokers,
  API keys). They never live in the repository (see ``.env.example``).
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Infrastructure settings resolved from environment variables / ``.env``."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    config_dir: Path = Field(default=PROJECT_ROOT / "config", alias="DE_CONFIG_DIR")
    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'decision_engine.db').as_posix()}",
        alias="DATABASE_URL",
    )
    redis_url: str | None = Field(default=None, alias="REDIS_URL")
    bus_backend: str | None = Field(default=None, alias="BUS_BACKEND")
    kafka_bootstrap_servers: str = Field(default="localhost:19092", alias="KAFKA_BOOTSTRAP_SERVERS")
    mlflow_tracking_uri: str | None = Field(default=None, alias="MLFLOW_TRACKING_URI")
    api_key: str | None = Field(default=None, alias="API_KEY")
    api_url: str = Field(default="http://localhost:8000", alias="API_URL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_json: bool = Field(default=True, alias="LOG_JSON")
    environment: str = Field(default="local", alias="ENVIRONMENT")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping")
    return data


class AppConfig:
    """Typed-access wrapper around the YAML configuration bundle."""

    FILES = ("config", "streaming_config", "model_config", "decision_policy", "features")

    def __init__(self, config_dir: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.config_dir = Path(config_dir or self.settings.config_dir)
        self.raw: dict[str, dict[str, Any]] = {}
        for name in self.FILES:
            path = self.config_dir / f"{name}.yaml"
            if not path.exists():
                raise FileNotFoundError(f"Missing configuration file: {path}")
            self.raw[name] = _load_yaml(path)

    # convenience views -------------------------------------------------
    @property
    def core(self) -> dict[str, Any]:
        return self.raw["config"]

    @property
    def streaming(self) -> dict[str, Any]:
        return self.raw["streaming_config"]

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model_config"]

    @property
    def policy(self) -> dict[str, Any]:
        return self.raw["decision_policy"]

    @property
    def features(self) -> dict[str, Any]:
        return self.raw["features"]

    @property
    def seed(self) -> int:
        return int(self.core["project"]["seed"])

    @property
    def window_minutes(self) -> int:
        return int(self.core["windowing"]["window_minutes"])

    @property
    def horizon(self) -> int:
        return int(self.core["target"]["horizon_windows"])

    @property
    def bus_backend(self) -> str:
        return (self.settings.bus_backend or self.streaming["bus"]["backend"]).lower()

    def path(self, key: str) -> Path:
        p = Path(self.core["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    def fingerprint(self, *names: str) -> str:
        """Stable SHA-256 (first 12 hex chars) of selected config sections."""
        selected = {n: self.raw[n] for n in (names or self.FILES)}
        blob = json.dumps(selected, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=4)
def get_config(config_dir: str | None = None) -> AppConfig:
    return AppConfig(Path(config_dir) if config_dir else None)


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
