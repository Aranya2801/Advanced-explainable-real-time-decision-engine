"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from decision_engine import __version__
from decision_engine.api.middleware import ApiMetrics, RateLimitMiddleware, RequestContextMiddleware
from decision_engine.api.routes.v1 import router
from decision_engine.api.state import AppState
from decision_engine.config import env_flag, get_config
from decision_engine.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def create_app(state: AppState | None = None) -> FastAPI:
    cfg = state.cfg if state else get_config()
    configure_logging("api", cfg.settings.log_level, cfg.settings.log_json)
    metrics = ApiMetrics()
    stream_gauge = Gauge("stream_counter", "Stream processor counters", ["name"], registry=metrics.registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app.state, "de"):
            app.state.de = AppState.build(cfg, embedded_processor=env_flag("EMBEDDED_PROCESSOR"))
        log.info("api_started", extra={"model_version": app.state.de.service.model_version})
        yield
        if app.state.de.bus is not None:
            app.state.de.bus.close()

    app = FastAPI(
        title=cfg.core["api"]["title"],
        version=__version__,
        lifespan=lifespan,
        description="Real-time explainable decision engine: calibrated predictions with conformal "
        "uncertainty, anomaly detection, SHAP + counterfactual explanations and a fully "
        "auditable, policy-driven decision layer.",
    )
    if state is not None:
        app.state.de = state
    app.add_middleware(RateLimitMiddleware, per_minute=int(cfg.core["api"]["rate_limit_per_minute"]))
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    app.add_middleware(
        CORSMiddleware, allow_origins=cfg.core["api"]["cors_origins"], allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", extra={"path": request.url.path})
        return JSONResponse({"detail": "internal error", "type": type(exc).__name__}, status_code=500)

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> PlainTextResponse:
        snap = app.state.de.cache.get("stream:metrics") or {}
        for k, v in (snap.get("counters") or {}).items():
            stream_gauge.labels(k).set(float(v))
        return PlainTextResponse(generate_latest(metrics.registry).decode(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"name": "Advanced Explainable Real-Time Decision Engine", "docs": "/docs", "health": "/api/v1/health"}

    return app


app = create_app()
