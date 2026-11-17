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
        "inflight": state.rate_limiter.inflight(tenant.id),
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
