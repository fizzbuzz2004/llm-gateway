"""Budget ledger: pre-flight checks plus post-hoc settlement.

Flow for each billable request:

1. ``reserve`` — atomically add an *estimated* cost to the tenant's monthly spend.
   If the cap would be crossed, the request is rejected with HTTP 402 before any
   upstream call happens (fail-closed, protects the enterprise from runaway spend).
2. ``settle`` — adjust the ledger by the difference between the estimate and the
   authoritative cost computed from upstream ``usage``. A refund is issued when
   the estimate overshot.
3. ``release`` — refund the full reservation when the request never reached a
   provider (auth failure, circuit open, connection refusal).

Ledger keys are month-scoped: ``budget:{tenant}:{YYYY-MM}`` so limits reset
naturally at the start of each calendar month (UTC).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from app.errors import budget_exceeded
from app.logging_config import get_logger
from app.storage.backend import StorageBackend
from app.tenants import TenantConfig

logger = get_logger(__name__)


def current_period(now: datetime | None = None) -> str:
    moment = now or datetime.now(UTC)
    return moment.strftime("%Y-%m")


@dataclass(frozen=True, slots=True)
class Reservation:
    """A held budget reservation that must be settled or released."""

    tenant_id: str
    period: str
    cost_key: str
    token_key: str
    estimated_cost: float
    estimated_tokens: int
    # Whether this reservation holds budget in each dimension.
    track_cost: bool = True
    track_tokens: bool = True

    @property
    def keys(self) -> tuple[str, str]:
        return self.cost_key, self.token_key


class BudgetLedger:
    """Tenant-scoped monthly spend and token accounting."""

    def __init__(self, backend: StorageBackend, ttl_seconds: int) -> None:
        self._backend = backend
        self._ttl = ttl_seconds

    def _keys(self, tenant_id: str, period: str) -> tuple[str, str]:
        return (
            f"budget:cost:{tenant_id}:{period}",
            f"budget:tokens:{tenant_id}:{period}",
        )

    async def spend_usd(self, tenant_id: str, period: str | None = None) -> float:
        cost_key, _ = self._keys(tenant_id, period or current_period())
        value = await self._backend.get(cost_key)
        return float(value or 0.0)

    async def tokens_used(self, tenant_id: str, period: str | None = None) -> int:
        _, token_key = self._keys(tenant_id, period or current_period())
        value = await self._backend.get(token_key)
        return int(float(value or 0))

    async def check(
        self, tenant: TenantConfig, estimated_cost: float, estimated_tokens: int
    ) -> None:
        """Read-only pre-flight check used for diagnostics and dry runs."""
        if tenant.monthly_budget_usd is None and tenant.monthly_token_budget is None:
            return
        period = current_period()
        if tenant.monthly_budget_usd is not None:
            spent = await self.spend_usd(tenant.id, period)
            if spent + estimated_cost > tenant.monthly_budget_usd:
                raise budget_exceeded(tenant.monthly_budget_usd, spent)
        if tenant.monthly_token_budget is not None:
            used = await self.tokens_used(tenant.id, period)
            if used + estimated_tokens > tenant.monthly_token_budget:
                raise budget_exceeded(float(tenant.monthly_token_budget), float(used))

    async def reserve(
        self, tenant: TenantConfig, estimated_cost: float, estimated_tokens: int
    ) -> Reservation | None:
        """Atomically reserve budget. Raises 402 when the tenant is out of budget."""
        period = current_period()
        cost_key, token_key = self._keys(tenant.id, period)
        reservation = Reservation(
            tenant_id=tenant.id,
            period=period,
            cost_key=cost_key,
            token_key=token_key,
            estimated_cost=estimated_cost,
            estimated_tokens=estimated_tokens,
            track_cost=tenant.monthly_budget_usd is not None,
            track_tokens=True,
        )

        if tenant.monthly_budget_usd is not None:
            ok, current = await self._backend.incr_capped(
                cost_key, estimated_cost, tenant.monthly_budget_usd, self._ttl
            )
            if not ok:
                raise budget_exceeded(tenant.monthly_budget_usd, current)

        # Token accounting runs for every tenant (usage reporting), but only
        # tenants with a token ceiling can be rejected by it.
        if tenant.monthly_token_budget is not None:
            ok, current = await self._backend.incr_capped(
                token_key, float(estimated_tokens), float(tenant.monthly_token_budget), self._ttl
            )
            if not ok:
                if tenant.monthly_budget_usd is not None:
                    await self._backend.incr_float(cost_key, -estimated_cost, self._ttl)
                raise budget_exceeded(float(tenant.monthly_token_budget), current)
        else:
            await self._backend.incr_float(token_key, float(estimated_tokens), self._ttl)
        return reservation

    async def settle(
        self,
        reservation: Reservation | None,
        *,
        actual_cost: float,
        actual_tokens: int,
    ) -> None:
        """Replace the reservation with the authoritative usage figures."""
        if reservation is None:
            return
        delta_cost = actual_cost - reservation.estimated_cost
        delta_tokens = float(actual_tokens - reservation.estimated_tokens)
        if delta_cost and reservation.track_cost:
            await self._backend.incr_float(reservation.cost_key, delta_cost, self._ttl)
        if delta_tokens and reservation.track_tokens:
            await self._backend.incr_float(reservation.token_key, delta_tokens, self._ttl)

    async def release(self, reservation: Reservation | None) -> None:
        """Refund a reservation that produced no billable work."""
        if reservation is None:
            return
        if reservation.estimated_cost and reservation.track_cost:
            await self._backend.incr_float(
                reservation.cost_key, -reservation.estimated_cost, self._ttl
            )
        if reservation.estimated_tokens and reservation.track_tokens:
            await self._backend.incr_float(
                reservation.token_key, -reservation.estimated_tokens, self._ttl
            )
