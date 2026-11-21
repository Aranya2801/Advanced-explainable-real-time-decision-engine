"""Cross-cutting API concerns: request IDs, structured access logs, latency, rate limiting."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from threading import Lock

from fastapi import Request, Response
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

from decision_engine.utils.logging import get_logger, request_id_var

log = get_logger("api.access")


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "api_requests_total", "API requests", ["method", "route", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "api_request_latency_seconds",
            "API latency",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registry,
        )


class RequestContextMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: object, metrics: ApiMetrics) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.metrics = metrics

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed = time.perf_counter() - start
            route = getattr(request.scope.get("route"), "path", request.url.path)
            self.metrics.requests.labels(request.method, route, str(status)).inc()
            self.metrics.latency.labels(route).observe(elapsed)
            log.info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "latency_ms": round(elapsed * 1000, 2),
                },
            )
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Response-Time-ms"] = f"{elapsed * 1000:.2f}"
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client token bucket (in-process). Use a gateway / Redis limiter when scaled out."""

    def __init__(self, app: object, per_minute: int) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.rate = per_minute / 60.0
        self.capacity = float(per_minute)
        self.buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (self.capacity, time.monotonic()))
        self.lock = Lock()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path in {"/metrics", "/api/v1/health"}:
            return await call_next(request)
        client = request.client.host if request.client else "anon"
        with self.lock:
            tokens, last = self.buckets[client]
            now = time.monotonic()
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.buckets[client] = (tokens, now)
                return JSONResponse({"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": "1"})
            self.buckets[client] = (tokens - 1, now)
        return await call_next(request)
