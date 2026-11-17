"""Administrative and health endpoints (tenant-scoped usage, breakers, health)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.deps import current_tenant, require_admin
from app.services.budget import current_period
from app.tenants import TenantConfig

router = APIRouter(tags=["admin"])


@router.get("/healthz", summary="Liveness probe")
async def healthz(request: Request) -> dict[str, Any]:
    backend_ok = await request.app.state.backend.ping()
    return {"status": "ok" if backend_ok else "degraded", "storage": "ok" if backend_ok else "down"}


@router.get("/readyz", summary="Readiness probe")
async def readyz(request: Request) -> dict[str, Any]:
    state = request.app.state
    storage_ok = await state.backend.ping()
    return {
        "ready": bool(storage_ok and state.tenants.tenants),
        "checks": {
            "storage": storage_ok,
            "tenants_loaded": len(state.tenants.tenants),
        },
    }


@router.get("/admin/metrics/summary", summary="Latency percentiles and error rates")
async def metrics_summary(request: Request) -> dict[str, Any]:
    """Latency percentiles per tenant plus subsystem health.

    Prometheus remains the source of truth; this exists for dashboards and
    on-call humans who need an instant answer without PromQL.
    """
    state = request.app.state
    tracker = state.services.latency
    return {
        "latency_by_tenant": tracker.summary(),
        "cache": {"enabled": state.cache is not None},
        "siem": state.exporter.stats(),
        "secrets": state.secrets.stats(),
        "guardrails": {"enabled": state.settings.guardrails_enabled},
        "tracing": {"enabled": bool(state.settings.otel_endpoint)},
        "replicas": "stateless - all counters in Redis"
        if state.backend.supports_scripting
        else "single-process (in-memory)",
    }


@router.get("/admin/rbac/matrix", summary="Effective model access per tenant")
async def rbac_matrix(request: Request) -> dict[str, Any]:
    """Show which models each tenant may use, and why a model is denied."""
    from app.security.rbac import ModelAccessController
    from app.usage import MODEL_RATES

    registry = request.app.state.tenants
    matrix: dict[str, Any] = {}
    for tenant in sorted(registry.tenants.values(), key=lambda t: t.id):
        allowed: list[str] = []
        denied: dict[str, str] = {}
        for model in sorted(MODEL_RATES):
            decision = ModelAccessController.evaluate(tenant, model)
            if decision.allowed:
                allowed.append(model)
            else:
                denied[model] = decision.rule
        matrix[tenant.id] = {
            "max_model_tier": tenant.max_model_tier,
            "allowed": allowed,
            "denied_count": len(denied),
            "denied": denied,
        }
    return {"matrix": matrix}


@router.get("/admin/cache/stats", summary="Cache configuration per tenant")
async def cache_stats(request: Request) -> dict[str, Any]:
    registry = request.app.state.tenants
    return {
        "enabled": request.app.state.cache is not None,
        "tenants": {
            tenant.id: {
                "enabled": tenant.cache_enabled,
                "ttl_seconds": tenant.cache_ttl_seconds,
                "semantic": tenant.cache_semantic,
                "similarity_threshold": tenant.cache_similarity_threshold,
            }
            for tenant in registry.tenants.values()
        },
    }


@router.get("/v1/usage", summary="Current-period usage for the calling tenant")
async def usage(
    request: Request,
    tenant: TenantConfig = Depends(current_tenant),
) -> dict[str, Any]:
    state = request.app.state
    period = current_period()
    spent = await state.ledger.spend_usd(tenant.id, period)
    tokens = await state.ledger.tokens_used(tenant.id, period)
    budget = tenant.monthly_budget_usd
    return {
        "tenant_id": tenant.id,
        "period": period,
        "spend_usd": round(spent, 8),
        "tokens": tokens,
        "budget_usd": budget,
        "remaining_usd": round(max(0.0, budget - spent), 8) if budget is not None else None,
        "utilization": round(spent / budget, 4) if budget else None,
        "rate_limit": {
            "requests_per_second": tenant.rate_per_second or state.settings.default_rate_per_second,
            "burst": tenant.burst or state.settings.default_burst,
        },
        "inflight": await state.concurrency.count(tenant.id),
        "max_concurrent_requests": tenant.max_concurrent_requests
        or state.settings.default_max_concurrent_requests,
        "cache": {
            "enabled": tenant.cache_enabled,
            "ttl_seconds": tenant.cache_ttl_seconds,
            "semantic": tenant.cache_semantic,
        },
        "guardrails": {
            "profile": tenant.guardrails
            if isinstance(tenant.guardrails, str)
            else (tenant.guardrails or {}).get(
                "profile", state.settings.guardrails_default_profile
            ),
        },
    }


@router.get(
    "/admin/tenants",
    summary="List tenants (secrets redacted)",
    dependencies=[Depends(require_admin)],
)
async def list_tenants(request: Request) -> dict[str, Any]:
    registry = request.app.state.tenants
    return {
        "tenants": [
            {
                "id": tenant.id,
                "name": tenant.name,
                "enabled": tenant.enabled,
                "allowed_models": tenant.allowed_models,
                "monthly_budget_usd": tenant.monthly_budget_usd,
                "provider_preference": tenant.provider_preference,
                "labels": tenant.labels,
            }
            for tenant in sorted(registry.tenants.values(), key=lambda t: t.id)
        ]
    }


@router.get(
    "/admin/breakers", summary="Circuit breaker states", dependencies=[Depends(require_admin)]
)
async def breakers(request: Request) -> dict[str, Any]:
    return {"breakers": request.app.state.breakers.snapshot()}


@router.get(
    "/admin/health/providers",
    summary="Configured provider endpoints",
    dependencies=[Depends(require_admin)],
)
async def provider_health(request: Request) -> dict[str, Any]:
    registry = request.app.state.registry
    return {
        "providers": [
            {
                "name": name,
                "base_url": getattr(registry.adapter(name), "_base_url", None),
            }
            for name in registry.providers()
        ]
    }
