"""Cache layer: Redis when ``REDIS_URL`` is set, an in-process TTL cache otherwise.

Purpose (why Redis exists in the architecture):
* the API and dashboard read "latest decision / features / stream metrics" per meter
  at high frequency — serving those from Redis keeps the read path off PostgreSQL;
* the stream worker and API are separate processes, so the "latest online feature
  vector" must live in shared state for ``POST /decision {meter_id}`` to use it.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Protocol

from decision_engine.utils.logging import get_logger

log = get_logger(__name__)


class Cache(Protocol):
    def set(self, key: str, value: Any, ttl: int | None = None) -> None: ...
    def get(self, key: str) -> Any | None: ...
    def ping(self) -> bool: ...


class MemoryCache:
    def __init__(self) -> None:
        self._d: dict[str, tuple[float | None, str]] = {}
        self._lock = threading.Lock()

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        with self._lock:
            self._d[key] = (time.time() + ttl if ttl else None, json.dumps(value, default=str))

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            exp, val = item
            if exp is not None and exp < time.time():
                del self._d[key]
                return None
            return json.loads(val)

    def ping(self) -> bool:
        return True


class RedisCache:
    def __init__(self, url: str, prefix: str = "de:") -> None:
        import redis

        self.prefix = prefix
        self.client = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        try:
            self.client.set(self.prefix + key, json.dumps(value, default=str), ex=ttl)
        except Exception as exc:  # cache is best-effort: never fail the pipeline on it
            log.warning("cache_set_failed", extra={"key": key, "error": str(exc)})

    def get(self, key: str) -> Any | None:
        try:
            raw = self.client.get(self.prefix + key)
        except Exception as exc:
            log.warning("cache_get_failed", extra={"key": key, "error": str(exc)})
            return None
        return json.loads(raw) if raw else None

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False


def build_cache(redis_url: str | None) -> Cache:
    if redis_url:
        try:
            c = RedisCache(redis_url)
            if c.ping():
                return c
            log.warning("redis_unreachable_fallback_memory", extra={"url": redis_url.split("@")[-1]})
        except ImportError:
            log.warning("redis_not_installed_fallback_memory")
    return MemoryCache()
