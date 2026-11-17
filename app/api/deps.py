"""Request authentication and shared FastAPI dependencies."""

from __future__ import annotations

import hmac

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.errors import unauthenticated
from app.logging_config import tenant_id_var
from app.tenants import TenantConfig

API_KEY_HEADER = "X-Gateway-API-Key"


def get_app_state(request: Request):
    return request.app.state


def current_tenant(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> TenantConfig:
    """Resolve the caller's tenant from ``X-Gateway-API-Key``.

    The header is also accepted as a bearer token so existing OpenAI-style SDKs can
    be pointed at the gateway with only a base-URL change. Query-string keys are
    rejected on purpose (they leak into access logs).
    """
    registry = request.app.state.tenants
    raw_key = request.headers.get(API_KEY_HEADER)
    if not raw_key:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            raw_key = authorization[7:].strip()
    if not raw_key:
        raise unauthenticated(f"Provide a tenant key in the '{API_KEY_HEADER}' header.")
    tenant = registry.authenticate(raw_key)
    if tenant is None:
        raise unauthenticated("API key is invalid, disabled or revoked.")
    token = tenant_id_var.set(tenant.id)
    request.state.tenant_id_token = token
    return tenant


def require_admin(request: Request) -> None:
    """Guard the admin surface with a separate shared secret when configured.

    Reads the *application's* settings (``app.state.settings``) rather than the
    global ones so injected/test configuration is always authoritative.
    """
    expected = request.app.state.settings.admin_api_key
    if not expected:
        return
    presented = request.headers.get("X-Admin-Key", "")
    if not hmac.compare_digest(presented, expected):
        from app.errors import forbidden

        raise forbidden("Admin credential required.")
