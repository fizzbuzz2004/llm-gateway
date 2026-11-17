"""Key/value storage abstraction with an in-memory fallback.

The gateway must be runnable with ``docker compose up`` (Redis present) *and* in
single-process dev/test mode (no Redis). Both backends expose the same async API;
the Redis one uses Lua scripts for atomicity where it matters.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from app.logging_config import get_logger

logger = get_logger(__name__)

#: Atomic token-bucket refill. Returns [allowed, remaining_ms_until_next_token].
_TOKEN_BUCKET_LUA = """
local key        = KEYS[1]
local now_ms     = tonumber(ARGV[1])
local capacity   = tonumber(ARGV[2])
local rate       = tonumber(ARGV[3])   -- tokens per second
local cost       = tonumber(ARGV[4])
local ttl_ms     = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1]) or capacity
local last   = tonumber(data[2]) or now_ms

local elapsed = math.max(0, now_ms - last) / 1000.0
tokens = math.min(capacity, tokens + elapsed * rate)

local allowed = 0
local retry_ms = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_ms = math.ceil(((cost - tokens) / rate) * 1000)
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now_ms)
redis.call('PEXPIRE', key, ttl_ms)
return {allowed, retry_ms, math.floor(tokens)}
"""

#: Atomically add to a usage counter and return the new total.
_INCREMENT_LUA = """
local key = KEYS[1]
local amount = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local total = redis.call('INCRBYFLOAT', key, amount)
if ttl > 0 then redis.call('EXPIRE', key, ttl) end
return total
"""

#: Conditional increment: only adds when the counter stays under a limit.
_INCREMENT_CAPPED_LUA = """
local key = KEYS[1]
local amount = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local current = tonumber(redis.call('GET', key) or '0')
if current + amount > limit then
  return {0, current}
end
local total = redis.call('INCRBYFLOAT', key, amount)
if ttl > 0 then redis.call('EXPIRE', key, ttl) end
return {1, total}
"""


class StorageBackend(ABC):
    """Minimal async KV interface used by the gateway."""

    @abstractmethod
    async def get(self, key: str) -> str | None: ...

    @abstractmethod
    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None: ...

    @abstractmethod
    async def incr_float(
        self, key: str, amount: float, ttl_seconds: int | None = None
    ) -> float: ...

    @abstractmethod
    async def incr_capped(
        self, key: str, amount: float, limit: float, ttl_seconds: int | None = None
    ) -> tuple[bool, float]: ...

    @abstractmethod
    async def token_bucket(
        self, key: str, capacity: int, rate_per_second: float, cost: int = 1
    ) -> tuple[bool, int, int]: ...

    #: True when the backend can run atomic server-side scripts and sorted sets.
    #: Callers use this to pick a cluster-safe path (Redis) or a local emulation.
    supports_scripting: bool = False

    async def eval_script(
        self, script: str, keys: list[str], args: list[float | int | str]
    ) -> list[int | float | str]:
        """Execute an atomic Lua script (Redis only)."""
        raise NotImplementedError

    async def zrem(self, key: str, member: str) -> None:
        """Remove a member from a sorted set (Redis only)."""
        raise NotImplementedError

    @abstractmethod
    async def ping(self) -> bool: ...

    @abstractmethod
    async def close(self) -> None: ...


class MemoryBackend(StorageBackend):
    """Process-local backend. Sufficient for dev and tests, not multi-replica."""

    def __init__(self) -> None:
        self._values: dict[str, tuple[float | str, float | None]] = {}
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = asyncio.Lock()

    def _expired(self, expires_at: float | None) -> bool:
        return expires_at is not None and expires_at <= time.monotonic()

    def _read(self, key: str) -> float | str | None:
        entry = self._values.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if self._expired(expires_at):
            self._values.pop(key, None)
            return None
        return value

    async def get(self, key: str) -> str | None:
        async with self._lock:
            value = self._read(key)
            return None if value is None else str(value)

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        async with self._lock:
            expires = time.monotonic() + ttl_seconds if ttl_seconds else None
            self._values[key] = (str(value), expires)

    async def incr_float(self, key: str, amount: float, ttl_seconds: int | None = None) -> float:
        async with self._lock:
            current = float(self._read(key) or 0.0)
            total = current + amount
            existing = self._values.get(key, (0, None))[1]
            expires = (
                existing
                if existing and not self._expired(existing)
                else (time.monotonic() + ttl_seconds if ttl_seconds else None)
            )
            self._values[key] = (str(total), expires)
            return total

    async def incr_capped(
        self, key: str, amount: float, limit: float, ttl_seconds: int | None = None
    ) -> tuple[bool, float]:
        async with self._lock:
            current = float(self._read(key) or 0.0)
            if current + amount > limit:
                return False, current
            total = current + amount
            self._values[key] = (
                str(total),
                time.monotonic() + ttl_seconds if ttl_seconds else None,
            )
            return True, total

    async def token_bucket(
        self, key: str, capacity: int, rate_per_second: float, cost: int = 1
    ) -> tuple[bool, int, int]:
        async with self._lock:
            now = time.monotonic()
            tokens, last = self._buckets.get(key, (float(capacity), now))
            tokens = min(float(capacity), tokens + (now - last) * rate_per_second)
            if tokens >= cost:
                tokens -= cost
                allowed, retry_ms = True, 0
            else:
                allowed = False
                retry_ms = int(((cost - tokens) / max(rate_per_second, 0.001)) * 1000)
            self._buckets[key] = (tokens, now)
            return allowed, retry_ms, int(tokens)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._values.clear()
        self._buckets.clear()


class RedisBackend(StorageBackend):
    """Redis-backed backend using Lua scripts for atomic operations."""

    def __init__(self, url: str, prefix: str = "llmgw") -> None:
        import redis.asyncio as redis  # imported lazily to keep memory mode dependency-free

        self._redis = redis.from_url(url, encoding="utf-8", decode_responses=True)
        self._prefix = prefix
        self._token_bucket = self._redis.register_script(_TOKEN_BUCKET_LUA)
        self._incr = self._redis.register_script(_INCREMENT_LUA)
        self._incr_capped = self._redis.register_script(_INCREMENT_CAPPED_LUA)

    def _k(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    async def get(self, key: str) -> str | None:
        return await self._redis.get(self._k(key))

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        await self._redis.set(self._k(key), str(value), ex=ttl_seconds)

    async def incr_float(self, key: str, amount: float, ttl_seconds: int | None = None) -> float:
        return float(await self._incr(keys=[self._k(key)], args=[amount, ttl_seconds or 0]))

    async def incr_capped(
        self, key: str, amount: float, limit: float, ttl_seconds: int | None = None
    ) -> tuple[bool, float]:
        result = await self._incr_capped(
            keys=[self._k(key)], args=[amount, limit, ttl_seconds or 0]
        )
        return bool(int(result[0])), float(result[1])

    async def token_bucket(
        self, key: str, capacity: int, rate_per_second: float, cost: int = 1
    ) -> tuple[bool, int, int]:
        now_ms = int(time.time() * 1000)
        result = await self._token_bucket(
            keys=[self._k(key)],
            args=[now_ms, capacity, rate_per_second, cost, 120_000],
        )
        return bool(int(result[0])), int(result[1]), int(result[2])

    supports_scripting = True

    async def eval_script(
        self, script: str, keys: list[str], args: list[float | int | str]
    ) -> list[int | float | str]:
        return await self._redis.eval(script, len(keys), *[self._k(k) for k in keys], *args)

    async def zrem(self, key: str, member: str) -> None:
        await self._redis.zrem(self._k(key), member)

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:  # noqa: BLE001 - health check reports rather than raises
            return False

    async def close(self) -> None:
        await self._redis.aclose()


async def build_backend(url: str | None, prefix: str) -> StorageBackend:
    """Connect to Redis when configured, otherwise start in memory mode."""
    if not url:
        logger.info("storage_backend_memory")
        return MemoryBackend()
    backend = RedisBackend(url, prefix)
    if not await backend.ping():
        logger.warning("redis_unavailable_falling_back_to_memory", extra={"url": url})
        await backend.close()
        return MemoryBackend()
    logger.info("storage_backend_redis")
    return backend
