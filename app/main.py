"""FastAPI application factory.

Middleware (outermost first): request context → tracing → router.

Startup builds every subsystem once per process. The gateway is **stateless**:
all cross-request state (budgets, rate limits, in-flight counts, cache) lives in
Redis, so any number of replicas can sit behind a load balancer.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.api import routes_admin, routes_proxy
from app.config import Settings, get_settings
from app.errors import GatewayError
from app.logging_config import configure_logging, get_logger, request_id_var, tenant_id_var
from app.observability.audit_export import build_exporter
from app.observability.metrics import get_metrics, reset_metrics
from app.observability.tracing import configure_tracing, current_trace_id, reset_tracing_for_tests
from app.providers.registry import ProviderRegistry
from app.resilience.circuit_breaker import BreakerRegistry
from app.security.guardrails import GuardrailEngine
from app.security.secrets import build_secret_manager
from app.services.budget import BudgetLedger
from app.services.cache import SemanticCache
from app.services.concurrency import ConcurrencyGuard
from app.services.gateway import GatewayService
from app.services.ratelimit import RateLimiter
from app.storage.backend import build_backend
from app.tenants import load_registry

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    configure_tracing(
        service_name=settings.otel_service_name,
        endpoint=settings.otel_endpoint,
        sample_ratio=settings.otel_sample_ratio,
        console=settings.otel_console_export,
    )
    metrics = get_metrics()
    app.state.metrics = metrics

    app.state.tenants = load_registry(settings.tenants_file)
    backend = await build_backend(settings.redis_url, settings.redis_prefix)
    app.state.backend = backend
    app.state.ledger = BudgetLedger(backend, settings.usage_ttl_seconds)
    app.state.rate_limiter = RateLimiter(backend, settings)
    app.state.concurrency = ConcurrencyGuard(
        backend, default_limit=settings.default_max_concurrent_requests
    )
    app.state.breakers = BreakerRegistry(
        failure_threshold=settings.breaker_failure_threshold,
        recovery_seconds=settings.breaker_recovery_seconds,
        half_open_max_calls=settings.breaker_half_open_max_calls,
    )
    app.state.secrets = build_secret_manager(
        backend=settings.secrets_backend,
        vault_address=settings.vault_address,
        vault_token=settings.vault_token,
        vault_mount=settings.vault_mount,
        aws_region=settings.aws_region,
        ttl_seconds=settings.secrets_ttl_seconds,
        strict=settings.secrets_strict,
    )
    app.state.cache = SemanticCache(backend) if settings.cache_enabled else None
    app.state.guardrails = GuardrailEngine()

    siem_headers: dict[str, str] = {}
    if settings.siem_token:
        siem_headers["Authorization"] = f"Bearer {settings.siem_token}"
    app.state.exporter = build_exporter(
        sink=settings.siem_sink,
        url=settings.siem_url,
        headers=siem_headers,
        file_path=settings.siem_file_path,
        s3_bucket=settings.siem_s3_bucket,
        s3_prefix=settings.siem_s3_prefix,
        splunk_hec=settings.siem_splunk_hec,
        batch_size=settings.siem_batch_size,
        flush_interval=settings.siem_flush_interval_seconds,
        metrics=metrics,
    )
    app.state.exporter.start()

    limits = httpx.Limits(max_connections=200, max_keepalive_connections=50, keepalive_expiry=30.0)
    timeout = httpx.Timeout(
        settings.request_timeout_seconds, connect=settings.connect_timeout_seconds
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
        metrics=metrics,
        cache=app.state.cache,
        guardrails=app.state.guardrails,
        secrets=app.state.secrets,
        exporter=app.state.exporter,
        concurrency=app.state.concurrency,
    )
    logger.info(
        "gateway_started",
        extra={
            "environment": settings.environment,
            "version": "2.0.0",
            "providers": app.state.registry.providers(),
            "tenants": len(app.state.tenants.tenants),
            "cache": bool(app.state.cache),
            "guardrails": settings.guardrails_enabled,
            "siem": settings.siem_sink,
            "secrets_backend": settings.secrets_backend,
            "otel": bool(settings.otel_endpoint),
        },
    )
    try:
        yield
    finally:
        await app.state.exporter.stop()
        await app.state.secrets.close()
        await app.state.http_client.aclose()
        await backend.close()
        logger.info("gateway_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI app. Tests pass explicit settings for isolation."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    reset_metrics()
    reset_tracing_for_tests()

    app = FastAPI(
        title="LLM Gateway",
        version="2.0.0",
        description=(
            "Multi-tenant, PII-redacting, budget-aware, cache-accelerated proxy for "
            "OpenAI, Anthropic and Gemini with guardrails and full observability."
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
        tenant_id_var.set(None)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Gateway-Latency-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        if trace_id := current_trace_id():
            response.headers["X-Trace-Id"] = trace_id
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        headers: dict[str, str] = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        if exc.status_code in {429, 402}:
            headers.setdefault("X-RateLimit-Remaining", "0")
        # Count rejections that never reach the service layer (auth, rate limit).
        metrics = getattr(request.app.state, "metrics", None)
        tenant_id = tenant_id_var.get()
        if metrics is not None and tenant_id:
            if exc.status_code == 402:
                metrics.budget_rejections.labels(tenant=tenant_id).inc()
            elif exc.status_code == 429 and exc.code == "rate_limited":
                metrics.rate_limit_rejections.labels(tenant=tenant_id).inc()
        return JSONResponse(
            exc.to_payload(getattr(request.state, "request_id", None)),
            status_code=exc.status_code,
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"path": request.url.path})
        request_id = getattr(request.state, "request_id", None)
        payload: dict[str, object] = {
            "error": {
                "code": "internal_error",
                "message": "An internal gateway error occurred.",
                "type": "gateway_error",
            }
        }
        if request_id:
            payload["error"]["request_id"] = request_id  # type: ignore[index]
        return JSONResponse(payload, status_code=500)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint(request: Request) -> Response:
        """Prometheus exposition endpoint (text/plain version 0.0.4)."""
        state = request.app.state
        if not state.settings.metrics_enabled:
            return Response(status_code=404)
        body, content_type = get_metrics().render()
        # Refresh breaker gauges so they are truthful even with no traffic.
        for key, snapshot in state.breakers.snapshot().items():
            tenant, _, provider = key.partition(":")
            get_metrics().set_breaker_state(tenant, provider, str(snapshot["state"]))
        return Response(content=body, media_type=content_type)

    app.include_router(routes_proxy.router)
    app.include_router(routes_admin.router)
    return app


app = create_app()
