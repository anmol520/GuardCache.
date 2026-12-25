"""Rate limiting backed by Redis (atomic Lua script) or in-memory window for tests."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis

# Atomic fixed-window increment: avoids INCR-without-EXPIRE race conditions.
_RATE_LIMIT_LUA = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
return {current, ttl}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int = 0


class RateLimiter(Protocol):
    async def check(self, key_id: str) -> RateLimitResult: ...
    async def ping(self) -> bool: ...


class MemoryRateLimiter:
    """In-memory fixed-window rate limiter (for pytest and memory dev mode)."""

    def __init__(self, *, max_requests: int, window_seconds: int) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._buckets: dict[str, tuple[int, float]] = {}

    async def check(self, key_id: str) -> RateLimitResult:
        now = time.monotonic()
        count, reset_at = self._buckets.get(key_id, (0, now + self._window_seconds))
        if now >= reset_at:
            count = 0
            reset_at = now + self._window_seconds
        count += 1
        self._buckets[key_id] = (count, reset_at)
        if count > self._max_requests:
            retry_after = max(1, math.ceil(reset_at - now))
            return RateLimitResult(
                allowed=False,
                limit=self._max_requests,
                remaining=0,
                retry_after_seconds=retry_after,
            )
        return RateLimitResult(
            allowed=True,
            limit=self._max_requests,
            remaining=self._max_requests - count,
        )

    async def ping(self) -> bool:
        return True


class RedisRateLimiter:
    """Redis fixed-window rate limiter using an atomic Lua script."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        max_requests: int,
        window_seconds: int,
        namespace: str = "llmgw:rl",
    ) -> None:
        self._redis = redis_client
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._namespace = namespace

    async def check(self, key_id: str) -> RateLimitResult:
        bucket = f"{self._namespace}:{key_id}"
        current, ttl = await self._redis.eval(
            _RATE_LIMIT_LUA,
            1,
            bucket,
            self._window_seconds,
        )
        current_int = int(current)
        ttl_int = max(1, int(ttl)) if int(ttl) > 0 else self._window_seconds
        if current_int > self._max_requests:
            return RateLimitResult(
                allowed=False,
                limit=self._max_requests,
                remaining=0,
                retry_after_seconds=ttl_int,
            )
        return RateLimitResult(
            allowed=True,
            limit=self._max_requests,
            remaining=self._max_requests - current_int,
        )

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False
