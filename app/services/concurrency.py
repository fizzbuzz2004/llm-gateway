"""Distributed concurrency accounting.

Requirement 6 asks for stateless replicas with Redis-backed *concurrent request
tracking*. An in-process counter cannot enforce a cluster-wide limit, so the
authoritative count lives in Redis.

Implementation: a sorted set per tenant where each member is a request id scored
by its start time (epoch ms). Entries older than the inflight timeout are pruned
on every read, which makes the count self-healing after a crashed replica — no
cleanup job required. The whole operation is a short Lua script so check-and-add
is atomic across replicas.

When no Redis is configured, an in-memory fallback keeps single-process dev
working with identical semantics.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from app.logging_config import get_logger
from app.storage.backend import StorageBackend

logger = get_logger(__name__)

#: A request older than this is considered abandoned (stale replica / crash).
INFLIGHT_TIMEOUT_SECONDS = 300

_ACQUIRE_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local cutoff = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
local ttl = tonumber(ARGV[5])
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local current = redis.call('ZCARD', key)
if current >= limit then
  return {0, current}
end
redis.call('ZADD', key, now_ms, member)
redis.call('EXPIRE', key, ttl)
return {1, current + 1}
"""

# NOTE: returns a one-element array because Redis Lua scripts must reply with a
# table to be decoded as a list; a bare integer comes back as a scalar.
_INFLIGHT_LUA = """
local key = KEYS[1]
redis.call('ZREMRANGEBYSCORE', key, '-inf', tonumber(ARGV[1]))
return {redis.call('ZCARD', key)}
"""


@dataclass(slots=True)
class ConcurrencyGuard:
    """Cluster-wide in-flight request limiter."""

    backend: StorageBackend
    default_limit: int = 64
    timeout_seconds: int = INFLIGHT_TIMEOUT_SECONDS
    _local: dict[str, dict[str, float]] = field(default_factory=dict, init=False)

    def _key(self, tenant_id: str) -> str:
        return f"inflight:{tenant_id}"

    async def acquire(self, tenant_id: str, limit: int | None = None) -> str | None:
        """Register an in-flight request. Returns a token, or None if at limit."""
        effective = limit or self.default_limit
        if effective <= 0:
            return None
        member = f"{uuid.uuid4().hex}"
        now_ms = int(time.time() * 1000)
        cutoff = now_ms - self.timeout_seconds * 1000

        if self.backend.supports_scripting:
            allowed, _count = await self.backend.eval_script(
                _ACQUIRE_LUA,
                [self._key(tenant_id)],
                [now_ms, cutoff, effective, member, self.timeout_seconds],
            )
            return member if int(allowed) == 1 else None

        bucket = self._local.setdefault(tenant_id, {})
        for stale in [k for k, ts in bucket.items() if ts < cutoff]:
            bucket.pop(stale, None)
        if len(bucket) >= effective:
            return None
        bucket[member] = now_ms
        return member

    async def release(self, tenant_id: str, token: str | None) -> None:
        if not token:
            return
        if self.backend.supports_scripting:
            await self.backend.zrem(self._key(tenant_id), token)
            return
        self._local.get(tenant_id, {}).pop(token, None)

    async def count(self, tenant_id: str) -> int:
        cutoff = int(time.time() * 1000) - self.timeout_seconds * 1000
        if self.backend.supports_scripting:
            reply = await self.backend.eval_script(_INFLIGHT_LUA, [self._key(tenant_id)], [cutoff])
            count = reply[0] if isinstance(reply, list) else reply
            return int(count)
        bucket = self._local.get(tenant_id, {})
        return len([ts for ts in bucket.values() if ts >= cutoff])
