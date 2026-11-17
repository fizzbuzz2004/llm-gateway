"""Tenant model and catalogue loading.

Tenant API keys are stored as SHA-256 digests, never in plaintext. A lookup index
maps digest -> tenant so authentication is O(1) and constant-time compared.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from app.errors import GatewayError
from app.logging_config import get_logger

logger = get_logger(__name__)


def hash_api_key(raw_key: str) -> str:
    """Return the hex SHA-256 digest used for key storage and comparison."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


class TenantConfig(BaseModel):
    """Declarative per-tenant configuration."""

    id: str = Field(min_length=1, max_length=64)
    name: str = ""
    key_hash: str = Field(min_length=64, max_length=64)
    enabled: bool = True

    # Governance -----------------------------------------------------------
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    # Monthly spend ceiling in USD. ``None`` disables the budget gate.
    monthly_budget_usd: float | None = None
    # Optional monthly token ceiling (independent of cost).
    monthly_token_budget: int | None = None
    pii_redaction: bool | None = None
    # PII categories this tenant wants redacted; empty => all enabled categories.
    pii_categories: list[str] = Field(default_factory=list)
    # Per-tenant provider routing preference, highest priority first.
    provider_preference: list[str] = Field(
        default_factory=lambda: ["openai", "anthropic", "gemini"]
    )

    # Fine-grained access control (RBAC) -----------------------------------
    # Hard deny list; glob patterns supported. Always wins over allow rules.
    denied_models: list[str] = Field(default_factory=list)
    # Highest tier this tenant may use: cheap | standard | premium | reasoning.
    max_model_tier: str | None = None
    # Optional positive tier enablement, e.g. ["cheap", "standard"].
    allowed_tiers: list[str] = Field(default_factory=list)
    # Optional per-provider restriction, e.g. ["anthropic"].
    allowed_providers: list[str] = Field(default_factory=list)

    # Rate limiting --------------------------------------------------------
    rate_per_second: float | None = None
    burst: int | None = None
    # Cluster-wide in-flight ceiling (distributed when Redis is configured).
    max_concurrent_requests: int | None = None

    # Semantic caching -----------------------------------------------------
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_semantic: bool = True
    cache_similarity_threshold: float = 0.92

    # Guardrails: profile name ("off"/"monitor"/"balanced"/"strict") or a mapping.
    guardrails: dict[str, Any] | str | None = None

    # Audit enrichment -----------------------------------------------------
    # Extra labels merged into every exported audit record for this tenant.
    audit_labels: dict[str, str] = Field(default_factory=dict)

    # Upstream credentials -------------------------------------------------
    # provider -> credential. Supports ``api_key`` or ``api_key_env`` indirection.
    credentials: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Free-form labels copied into audit records (cost centre, team, ...).
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("key_hash")
    @classmethod
    def _validate_hash(cls, value: str) -> str:
        int(value, 16)  # raises if not hexadecimal
        return value.lower()

    @field_validator("provider_preference")
    @classmethod
    def _validate_preference(cls, value: list[str]) -> list[str]:
        allowed = {"openai", "anthropic", "gemini"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown providers in preference: {sorted(unknown)}")
        return value

    @field_validator("max_model_tier")
    @classmethod
    def _validate_tier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        allowed = {"cheap", "standard", "premium", "reasoning"}
        lowered = value.strip().lower()
        if lowered not in allowed:
            raise ValueError(f"max_model_tier must be one of {sorted(allowed)}")
        return lowered

    @field_validator("allowed_tiers")
    @classmethod
    def _validate_allowed_tiers(cls, value: list[str]) -> list[str]:
        allowed = {"cheap", "standard", "premium", "reasoning"}
        unknown = {t.lower() for t in value} - allowed
        if unknown:
            raise ValueError(f"unknown tiers: {sorted(unknown)}")
        return [t.lower() for t in value]

    @field_validator("cache_similarity_threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("cache_similarity_threshold must be within (0, 1]")
        return value

    def model_allowed(self, model: str) -> bool:
        """Return True when the model matches any configured glob pattern."""
        return any(fnmatch.fnmatchcase(model, pattern) for pattern in self.allowed_models)

    def is_denied(self, model: str) -> bool:
        """Return True when the model matches a hard-deny glob."""
        return any(fnmatch.fnmatchcase(model, pattern) for pattern in self.denied_models)

    def credential_ref(self, provider: str) -> dict[str, Any] | None:
        """Return the raw credential descriptor for async resolution.

        Returns ``None`` when the tenant has no credential configured for the
        provider. Resolution to a secret value happens in :class:`SecretManager`.
        """
        entry = self.credentials.get(provider)
        return dict(entry) if entry else None

    def credential_for(self, provider: str) -> str | None:
        """Synchronously resolve a literal or env-var credential.

        Kept for backwards compatibility and used as the fallback when the async
        secret manager is unavailable (tests, simple deployments).
        """
        import os

        entry = self.credentials.get(provider) or {}
        if api_key := entry.get("api_key"):
            return str(api_key)
        if env_name := entry.get("api_key_env"):
            return os.environ.get(str(env_name))
        return None


@dataclass(slots=True)
class TenantRegistry:
    """In-memory, immutable view of the tenant catalogue."""

    tenants: dict[str, TenantConfig] = field(default_factory=dict)
    by_key_hash: dict[str, TenantConfig] = field(default_factory=dict)

    def add(self, tenant: TenantConfig) -> None:
        self.tenants[tenant.id] = tenant
        self.by_key_hash[tenant.key_hash] = tenant

    def authenticate(self, raw_key: str | None) -> TenantConfig | None:
        """Constant-time-ish lookup of a tenant by presented API key."""
        if not raw_key:
            return None
        digest = hash_api_key(raw_key)
        candidate = self.by_key_hash.get(digest)
        if candidate is None:
            return None
        # Defend against hash lookup timing differences.
        if not hmac.compare_digest(candidate.key_hash, digest):
            return None
        return candidate if candidate.enabled else None

    def get(self, tenant_id: str) -> TenantConfig:
        tenant = self.tenants.get(tenant_id)
        if tenant is None:
            raise GatewayError(404, "not_found", f"Tenant '{tenant_id}' not found.")
        return tenant


def _load_raw(path: Path) -> dict[str, Any]:
    if not path.exists():
        logger.warning("tenants_file_missing", extra={"path": str(path)})
        return {"tenants": []}
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:  # noqa: SIM108 - explicit branch reads clearer
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict) or "tenants" not in data:
        raise ValueError(f"{path} must contain a top-level 'tenants' list")
    return data


def load_registry(path: Path) -> TenantRegistry:
    """Parse the tenant catalogue, rejecting duplicate ids or key digests."""
    raw = _load_raw(path)
    registry = TenantRegistry()
    for item in raw.get("tenants", []):
        tenant = TenantConfig.model_validate(item)
        if tenant.id in registry.tenants:
            raise ValueError(f"duplicate tenant id: {tenant.id}")
        if tenant.key_hash in registry.by_key_hash:
            raise ValueError(f"duplicate key_hash for tenant: {tenant.id}")
        registry.add(tenant)
    logger.info("tenant_catalogue_loaded", extra={"count": len(registry.tenants)})
    return registry
