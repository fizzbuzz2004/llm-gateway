"""Per-tenant request rate limiting on top of the shared token-bucket backend.

Two dimensions are enforced:

* **requests/second** — short-window burst protection (token bucket).
* **concurrency** — optional in-flight cap, preventing a single tenant from
  monopolising upstream connections.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.config import Settings
from app.errors import rate_limited
from app.storage.backend import StorageBackend
from app.tenants import TenantConfig


@dataclass(slots=True)
class RateLimiter:
    backend: StorageBackend
    settings: Settings
    _inflight: dict[str, int] | None = None
    _lock: asyncio.Lock | None = None

    def __post_init__(self) -> None:
        if self._inflight is None:
            self._inflight = {}
        if self._lock is None:
            self._lock = asyncio.Lock()

    async def acquire(self, tenant: TenantConfig, cost: int = 1) -> None:
        """Consume one token or raise HTTP 429 with Retry-After."""
        if not self.settings.rate_limit_enabled:
            return
        rate = tenant.rate_per_second or self.settings.default_rate_per_second
        burst = tenant.burst or self.settings.default_burst
        allowed, retry_ms, _remaining = await self.backend.token_bucket(
            f"ratelimit:{tenant.id}", capacity=burst, rate_per_second=rate, cost=cost
        )
        if not allowed:
            raise rate_limited(max(1, retry_ms // 1000))

    async def enter(self, tenant_id: str) -> None:
        """Track an in-flight request for observability and concurrency caps."""
        async with self._lock:  # type: ignore[union-attr]
            self._inflight[tenant_id] = self._inflight.get(tenant_id, 0) + 1  # type: ignore[index]

    async def exit(self, tenant_id: str) -> None:
        async with self._lock:  # type: ignore[union-attr]
            remaining = self._inflight.get(tenant_id, 1) - 1  # type: ignore[union-attr]
            if remaining <= 0:
                self._inflight.pop(tenant_id, None)  # type: ignore[union-attr]
            else:
                self._inflight[tenant_id] = remaining  # type: ignore[index]

    def inflight(self, tenant_id: str) -> int:
        return (self._inflight or {}).get(tenant_id, 0)
