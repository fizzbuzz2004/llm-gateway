"""FastAPI application factory.

Middleware order matters and is applied bottom-up in Starlette, so the registered
order here is already the desired outer-to-inner sequence:

    RequestContext (id, timing) → error envelope → router
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import routes_admin, routes_proxy
from app.config import Settings, get_settings
from app.errors import GatewayError
from app.logging_config import configure_logging, get_logger, request_id_var, tenant_id_var
from app.providers.registry import ProviderRegistry
from app.resilience.circuit_breaker import BreakerRegistry
from app.services.budget import BudgetLedger
from app.services.gateway import GatewayService
from app.services.ratelimit import RateLimiter
from app.storage.backend import build_backend
from app.tenants import load_registry

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    app.state.tenants = load_registry(settings.tenants_file)
    app.state.backend = await build_backend(settings.redis_url, settings.redis_prefix)
    app.state.ledger = BudgetLedger(app.state.backend, settings.usage_ttl_seconds)
    app.state.rate_limiter = RateLimiter(app.state.backend, settings)
    app.state.breakers = BreakerRegistry(
        failure_threshold=settings.breaker_failure_threshold,
        recovery_seconds=settings.breaker_recovery_seconds,
        half_open_max_calls=settings.breaker_half_open_max_calls,
    )

    limits = httpx.Limits(
        max_connections=200,
        max_keepalive_connections=50,
        keepalive_expiry=30.0,
    )
    timeout = httpx.Timeout(
        settings.request_timeout_seconds,
        connect=settings.connect_timeout_seconds,
    )
    app.state.http_client = httpx.AsyncClient(
        limits=limits, timeout=timeout, follow_redirects=False
    )
    app.state.registry = ProviderRegistry(app.state.http_client, settings)
    app.state.services = GatewayService(
        settings=settings,
        registry=app.state.registry,
        ledger=app.state.ledger,
        breakers=app.state.breakers,
    )
    logger.info(
        "gateway_started",
        extra={
            "environment": settings.environment,
            "providers": app.state.registry.providers(),
            "tenants": len(app.state.tenants.tenants),
        },
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()
        await app.state.backend.close()
        logger.info("gateway_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI app. Tests pass explicit settings for isolation."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description=(
            "Multi-tenant, PII-redacting, budget-aware proxy for OpenAI, Anthropic and Gemini."
        ),
        lifespan=lifespan,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url=None,
    )
    app.state.settings = settings

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
            tenant_id_var.set(None)
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Gateway-Latency-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        headers: dict[str, str] = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        if exc.status_code == 429:
            headers.setdefault("X-RateLimit-Remaining", "0")
        return JSONResponse(
            exc.to_payload(getattr(request.state, "request_id", None)),
            status_code=exc.status_code,
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"path": request.url.path})
        request_id = getattr(request.state, "request_id", None)
        payload = {
            "error": {
                "code": "internal_error",
                "message": "An internal gateway error occurred.",
                "type": "gateway_error",
            }
        }
        if request_id:
            payload["error"]["request_id"] = request_id
        return JSONResponse(payload, status_code=500)

    app.include_router(routes_proxy.router)
    app.include_router(routes_admin.router)
    return app


app = create_app()
