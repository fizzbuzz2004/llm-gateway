"""Circuit breaker state machine (closed → open → half-open → closed).

Why a circuit breaker on an LLM gateway: provider incidents are correlated, so
continuing to queue requests at a failing upstream burns tenant budget on
timeouts and amplifies the outage. Once the failure threshold is crossed the
breaker trips open, requests fail fast with 503 + Retry-After, and a single
probe is allowed through after the recovery window.

State is per (provider, tenant) so one tenant's bad credential cannot trip the
breaker for everybody else.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum

from app.errors import circuit_open
from app.logging_config import get_logger

logger = get_logger(__name__)


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class CircuitBreaker:
    """Count-based breaker with a single half-open probe."""

    failure_threshold: int = 5
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1

    _state: BreakerState = field(default=BreakerState.CLOSED, init=False)
    _failures: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _half_open_calls: int = field(default=0, init=False)
    _successes: int = field(default=0, init=False)

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and self._ready_to_probe():
            return BreakerState.HALF_OPEN
        return self._state

    def _ready_to_probe(self) -> bool:
        return time.monotonic() - self._opened_at >= self.recovery_seconds

    def retry_after(self) -> int:
        remaining = self.recovery_seconds - (time.monotonic() - self._opened_at)
        return max(1, int(remaining) + 1)

    def allow_request(self) -> bool:
        """Return True when a call may proceed; may transition to half-open."""
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.OPEN:
            return False
        # HALF_OPEN: admit a limited number of probes.
        if self._half_open_calls < self.half_open_max_calls:
            self._half_open_calls += 1
            self._state = BreakerState.HALF_OPEN
            return True
        return False

    def record_success(self) -> None:
        if self._state is not BreakerState.CLOSED:
            logger.warning("circuit_closed", extra={"previous_state": str(self._state)})
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._half_open_calls = 0
        self._successes += 1

    def record_failure(self) -> None:
        """Count a failure; trip the breaker once the threshold is reached."""
        self._failures += 1
        if self._state is BreakerState.HALF_OPEN or self._failures >= self.failure_threshold:
            self._trip()

    def record_ignored(self) -> None:
        """A 4xx from upstream is the caller's fault: do not trip the breaker."""
        if self._state is BreakerState.HALF_OPEN:
            self._half_open_calls = max(0, self._half_open_calls - 1)

    def _trip(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = time.monotonic()
        self._half_open_calls = 0
        logger.warning(
            "circuit_opened",
            extra={"failures": self._failures, "recovery_seconds": self.recovery_seconds},
        )

    def raise_if_open(self, provider: str) -> None:
        if not self.allow_request():
            raise circuit_open(provider, self.retry_after())

    def snapshot(self) -> dict[str, object]:
        return {
            "state": str(self.state),
            "failures": self._failures,
            "successes": self._successes,
            "retry_after": self.retry_after() if self.state is BreakerState.OPEN else 0,
        }


class BreakerRegistry:
    """Holds one breaker per (tenant, provider) pair."""

    def __init__(
        self, failure_threshold: int, recovery_seconds: float, half_open_max_calls: int
    ) -> None:
        self._threshold = failure_threshold
        self._recovery = recovery_seconds
        self._half_open = half_open_max_calls
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}

    def get(self, tenant_id: str, provider: str) -> CircuitBreaker:
        key = (tenant_id, provider)
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(
                failure_threshold=self._threshold,
                recovery_seconds=self._recovery,
                half_open_max_calls=self._half_open,
            )
            self._breakers[key] = breaker
        return breaker

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            f"{tenant}:{provider}": breaker.snapshot()
            for (tenant, provider), breaker in self._breakers.items()
        }
