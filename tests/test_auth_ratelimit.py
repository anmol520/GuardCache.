"""Tests for API key authentication and rate limiting."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.cache.embeddings import HashingEmbedder
from app.cache.semantic_cache import MemoryCacheBackend
from app.config import Settings
from app.llm.mock import MockLLMClient
from app.main import create_app
from app.ratelimit.limiter import MemoryRateLimiter, RedisRateLimiter


def test_missing_and_invalid_api_key_rejected(client: TestClient) -> None:
    r_missing = client.post("/ask", json={"question": "Hello"})
    assert r_missing.status_code == 401

    r_bad = client.post("/ask", headers={"X-API-Key": "wrong-key"}, json={"question": "Hello"})
    assert r_bad.status_code == 401

    r_stats = client.get("/stats")
    assert r_stats.status_code == 401


def test_rate_limiter_enforces_429_and_logs_it(tmp_path: Path) -> None:
    settings = Settings(
        llm_provider="mock",
        gateway_api_keys="k1",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'rl.sqlite').as_posix()}",
        cache_backend="memory",
        rate_limit_backend="memory",
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
        router_artifact_path=str(tmp_path / "none.joblib"),
    )
    app = create_app(
        settings,
        llm_client_override=MockLLMClient(),
        cache_backend_override=MemoryCacheBackend(),
        rate_limiter_override=MemoryRateLimiter(max_requests=2, window_seconds=60),
        embedder_override=HashingEmbedder(),
    )
    with TestClient(app) as tc:
        headers = {"X-API-Key": "k1"}
        assert tc.post("/ask", headers=headers, json={"question": "q1"}).status_code == 200
        assert tc.post("/ask", headers=headers, json={"question": "q2"}).status_code == 200
        r3 = tc.post("/ask", headers=headers, json={"question": "q3"})
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1

        stats = tc.get("/stats", headers=headers).json()
        assert stats["total_requests"] == 3
        assert stats["successful_requests"] == 2
        assert stats["rate_limited_requests"] == 1


async def test_redis_rate_limiter_uses_atomic_lua() -> None:
    class FakeRedis:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, str, int]] = []
            self.count = 0

        async def eval(self, script: str, numkeys: int, key: str, window: int):  # type: ignore[no-untyped-def]
            self.calls.append((script, numkeys, key, window))
            self.count += 1
            return [self.count, window]

        async def ping(self) -> bool:
            return True

    fake = FakeRedis()
    limiter = RedisRateLimiter(fake, max_requests=2, window_seconds=30)  # type: ignore[arg-type]
    r1 = await limiter.check("abc123")
    r2 = await limiter.check("abc123")
    r3 = await limiter.check("abc123")
    assert (r1.allowed, r1.remaining) == (True, 1)
    assert (r2.allowed, r2.remaining) == (True, 0)
    assert (r3.allowed, r3.retry_after_seconds) == (False, 30)
    assert "INCR" in fake.calls[0][0] and "EXPIRE" in fake.calls[0][0]
