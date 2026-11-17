"""Runtime credential resolution from external secret managers.

Tenant configs reference secrets *symbolically*; the value is fetched at runtime
and cached in memory with a TTL. Supported backends:

* ``env``    — environment variables (default; existing behaviour)
* ``vault``  — HashiCorp Vault KV v2 (AppRole or token auth via ``hvac`` if
               installed, otherwise plain HTTP against the Vault API)
* ``aws``    — AWS Secrets Manager (via ``boto3`` if installed)

Failure policy is configurable: ``strict`` refuses to start/serve (fail-closed,
correct for production), ``degrade`` falls back to env vars (convenient for
local development). A failed refresh keeps serving the last known-good value
rather than dropping traffic.

Secrets are never logged, never included in spans, and are redacted from error
payloads by construction (errors are built from exception *classes*, not text).
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import httpx

from app.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_TTL_SECONDS = 300


class Backend(StrEnum):
    ENV = "env"
    VAULT = "vault"
    AWS = "aws"


class SecretError(RuntimeError):
    """Raised when a secret cannot be resolved under a strict policy."""


@dataclass(frozen=True, slots=True)
class SecretRef:
    """A symbolic reference to a credential.

    Accepted forms in tenant YAML::

        credentials:
          openai:
            secret: openai/api-key          # backend-specific path
            backend: vault                  # optional override
    """

    name: str
    backend: Backend = Backend.ENV

    @classmethod
    def parse(cls, entry: dict[str, Any]) -> SecretRef | None:
        if name := entry.get("secret"):
            backend = Backend(str(entry.get("backend", Backend.ENV)).lower())
            return cls(str(name), backend)
        return None


class SecretProvider(Protocol):
    """Backend contract."""

    name: str

    async def fetch(self, ref: SecretRef) -> str | None: ...

    async def close(self) -> None: ...


class EnvSecretProvider:
    name = "env"

    async def fetch(self, ref: SecretRef) -> str | None:
        return os.environ.get(ref.name)

    async def close(self) -> None:
        return None


class VaultSecretProvider:
    """HashiCorp Vault KV v2 reader.

    Uses the HTTP API directly so no extra dependency is required:
    ``GET {addr}/v1/{mount}/data/{path}`` with ``X-Vault-Token``.
    """

    name = "vault"

    def __init__(
        self,
        address: str,
        token: str | None = None,
        *,
        mount: str = "secret",
        client: httpx.AsyncClient | None = None,
        timeout: float = 5.0,
    ) -> None:
        self._address = address.rstrip("/")
        self._token = token or os.environ.get("VAULT_TOKEN", "")
        self._mount = mount
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def fetch(self, ref: SecretRef) -> str | None:
        # ``path#field`` selects a specific key inside the secret.
        path, _, key = ref.name.partition("#")
        url = f"{self._address}/v1/{self._mount}/data/{path.lstrip('/')}"
        try:
            response = await self._client.get(url, headers={"X-Vault-Token": self._token})
        except httpx.HTTPError:
            logger.warning("vault_unreachable")
            return None
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            logger.warning("vault_error", extra={"status": response.status_code})
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        payload = (data.get("data") or {}).get("data") or {}
        if key:
            value = payload.get(key)
            return str(value) if value is not None else None
        # Default: the ``api_key`` field, or the single field if unambiguous.
        if "api_key" in payload:
            return str(payload["api_key"])
        if len(payload) == 1:
            return str(next(iter(payload.values())))
        return None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class AwsSecretProvider:
    """AWS Secrets Manager reader (requires the optional ``boto3`` package)."""

    name = "aws"

    def __init__(self, region: str | None = None, client: Any | None = None) -> None:
        self._region = region or os.environ.get("AWS_REGION", "eu-central-1")
        self._client = client
        self._available = client is not None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3  # type: ignore[import-not-found]

            self._client = boto3.client("secretsmanager", region_name=self._region)
            self._available = True
        except Exception as exc:  # noqa: BLE001 - optional dependency
            logger.warning("aws_secrets_unavailable", extra={"error": exc.__class__.__name__})
            self._client = None
        return self._client

    async def fetch(self, ref: SecretRef) -> str | None:
        client = self._ensure_client()
        if client is None:
            return None
        secret_id, _, key = ref.name.partition("#")
        try:
            # boto3 is synchronous; run off the event loop.
            response = await asyncio.to_thread(client.get_secret_value, SecretId=secret_id)
        except Exception as exc:  # noqa: BLE001 - boto3 raises dynamic types
            logger.warning("aws_secret_fetch_failed", extra={"error": exc.__class__.__name__})
            return None
        raw = response.get("SecretString")
        if not raw:
            return None
        try:
            import json

            parsed = json.loads(raw)
        except ValueError:
            return raw if not key else None
        if isinstance(parsed, dict):
            if key:
                value = parsed.get(key)
                return str(value) if value is not None else None
            if "api_key" in parsed:
                return str(parsed["api_key"])
            if len(parsed) == 1:
                return str(next(iter(parsed.values())))
            return None
        return str(parsed)

    async def close(self) -> None:
        return None


@dataclass(slots=True)
class _CachedSecret:
    value: str
    expires_at: float
    backend: str


@dataclass(slots=True)
class SecretManager:
    """Resolves and caches credentials across backends."""

    providers: dict[Backend, SecretProvider] = field(default_factory=dict)
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS
    strict: bool = False
    _cache: dict[str, _CachedSecret] = field(default_factory=dict, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def __post_init__(self) -> None:
        if Backend.ENV not in self.providers:
            self.providers[Backend.ENV] = EnvSecretProvider()

    async def resolve(self, ref: SecretRef) -> str | None:
        """Return the secret value, using cache when fresh."""
        cache_key = f"{ref.backend}:{ref.name}"
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached and cached.expires_at > now:
            return cached.value

        async with self._lock:
            cached = self._cache.get(cache_key)
            if cached and cached.expires_at > time.monotonic():
                return cached.value
            provider = self.providers.get(ref.backend)
            value = await provider.fetch(ref) if provider else None
            if value:
                self._cache[cache_key] = _CachedSecret(
                    value=value,
                    expires_at=time.monotonic() + self.ttl_seconds,
                    backend=str(ref.backend),
                )
                return value

            # Backend miss. In strict mode a previously cached value is still
            # preferable to dropping traffic; with no cached value, fail closed.
            if cached:
                logger.warning("secret_refresh_failed_using_stale", extra={"ref": ref.name})
                return cached.value
            if self.strict and ref.backend is not Backend.ENV:
                raise SecretError(f"secret '{ref.name}' unavailable from {ref.backend}")
            if ref.backend is not Backend.ENV:
                # Graceful degradation: try env as a last resort.
                fallback = await self.providers[Backend.ENV].fetch(
                    SecretRef(ref.name.replace("/", "_").upper(), Backend.ENV)
                )
                if fallback:
                    logger.warning("secret_backend_fallback_to_env", extra={"ref": ref.name})
                    return fallback
            return None

    def stats(self) -> dict[str, Any]:
        return {
            "backends": sorted(p.name for p in self.providers.values()),
            "cached": len(self._cache),
            "ttl_seconds": self.ttl_seconds,
            "strict": self.strict,
        }

    def clear(self) -> None:
        self._cache.clear()

    async def close(self) -> None:
        for provider in self.providers.values():
            await provider.close()


def build_secret_manager(
    *,
    backend: str = "env",
    vault_address: str | None = None,
    vault_token: str | None = None,
    vault_mount: str = "secret",
    aws_region: str | None = None,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    strict: bool = False,
) -> SecretManager:
    """Construct a manager with the configured backends available."""
    providers: dict[Backend, SecretProvider] = {Backend.ENV: EnvSecretProvider()}
    chosen = Backend(str(backend).lower())
    if chosen is Backend.VAULT and vault_address:
        providers[Backend.VAULT] = VaultSecretProvider(
            vault_address, vault_token, mount=vault_mount
        )
    elif chosen is Backend.AWS:
        providers[Backend.AWS] = AwsSecretProvider(aws_region)
    return SecretManager(providers=providers, ttl_seconds=ttl_seconds, strict=strict)
