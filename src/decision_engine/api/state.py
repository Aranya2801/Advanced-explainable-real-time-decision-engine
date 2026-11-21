"""Application state container (dependency injection for routes and tests)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from decision_engine.cache.store import Cache, build_cache
from decision_engine.config import AppConfig, get_config
from decision_engine.database.repository import Repository
from decision_engine.models.bundle import ModelBundle
from decision_engine.models.registry import ModelRegistry
from decision_engine.pipeline.processor import StreamProcessor
from decision_engine.pipeline.service import DecisionService
from decision_engine.streaming.bus import EventBus, build_bus
from decision_engine.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class AppState:
    cfg: AppConfig
    repo: Repository | None
    cache: Cache
    bundle: ModelBundle | None
    service: DecisionService
    bus: EventBus | None = None
    processor: StreamProcessor | None = None

    @classmethod
    def build(
        cls,
        cfg: AppConfig | None = None,
        embedded_processor: bool = False,
        repo: Repository | None = None,
        bundle: ModelBundle | None = None,
    ) -> AppState:
        cfg = cfg or get_config()
        s = cfg.settings
        if repo is None:
            try:
                repo = Repository(s.database_url)
                repo.create_all()
            except Exception as exc:  # DB down at startup: serve degraded, report in /health
                log.error("database_unavailable", extra={"error": str(exc)[:200]})
                repo = None
        cache = build_cache(s.redis_url)
        if bundle is None:
            try:
                bundle = ModelRegistry(cfg.path("models_dir")).load_champion()
            except Exception as exc:
                log.error("model_load_failed", extra={"error": str(exc)[:200]})
                bundle = None
        service = DecisionService(cfg, bundle)
        bus = None
        if cfg.bus_backend == "kafka":
            try:
                bus = build_bus("kafka", s.kafka_bootstrap_servers, "decision-engine-api")
            except Exception as exc:
                log.error("kafka_unavailable", extra={"error": str(exc)[:200]})
        processor = None
        if embedded_processor and bus is None:
            processor = StreamProcessor(cfg, service, repo, cache)
        return cls(cfg, repo, cache, bundle, service, bus, processor)

    def latest_features(self, meter_id: str) -> dict[str, Any] | None:
        f = self.cache.get(f"features:latest:{meter_id}")
        if f is None and self.processor is not None:
            f = self.processor.online.latest.get(meter_id)
        if f is None and self.repo is not None:
            f = self.repo.latest_features(meter_id)
        return f
