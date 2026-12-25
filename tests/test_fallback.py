"""Tests for timeouts, retries, exponential backoff, Retry-After, and backup model fallback."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.llm.base import LLMError, LLMResult
from app.llm.fallback import FallbackLLMClient
from app.llm.gemini import GeminiClient
from app.llm.mock import MockLLMClient


async def test_retries_transient_error_then_succeeds() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def error_hook(model: str, q: str, idx: int) -> LLMError | None:
        if idx < 2:
            return LLMError("rate limited", status_code=429, retryable=True, error_type="rate_limited")
        return None

    client = FallbackLLMClient(
        MockLLMClient(error_hook=error_hook),
        backup_model="mock-backup",
        max_retries=2,
        base_delay_seconds=0.5,
        max_delay_seconds=4.0,
        sleep_fn=fake_sleep,
        jitter_fn=lambda lo, hi: hi,  # deterministic upper bound
    )
    res = await client.generate("hello", model="mock-cheap")
    assert res.model == "mock-cheap"
    assert res.fallback_used is False
    assert res.retries == 2
    assert sleeps == [0.5, 1.0]
    assert len(res.attempts) == 3


async def test_honors_retry_after_capped_by_max_delay() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def error_hook(model: str, q: str, idx: int) -> LLMError | None:
        if idx == 0:
            return LLMError(
                "429", status_code=429, retryable=True, retry_after_seconds=99.0, error_type="rate_limited"
            )
        return None

    client = FallbackLLMClient(
        MockLLMClient(error_hook=error_hook),
        backup_model="mock-backup",
        max_retries=1,
        max_delay_seconds=3.0,
        sleep_fn=fake_sleep,
    )
    res = await client.generate("hello", model="mock-cheap")
    assert res.retries == 1
    assert sleeps == [3.0]


async def test_falls_back_to_backup_model_after_retries_exhausted() -> None:
    def error_hook(model: str, q: str, idx: int) -> LLMError | None:
        if model == "mock-cheap":
            return LLMError("upstream down", status_code=503, retryable=True, error_type="upstream_error")
        return None

    client = FallbackLLMClient(
        MockLLMClient(error_hook=error_hook),
        backup_model="mock-backup",
        max_retries=1,
        base_delay_seconds=0.0,
    )
    res = await client.generate("hello", model="mock-cheap")
    assert res.model == "mock-backup"
    assert res.fallback_used is True
    assert res.retries == 1
    assert [a.model for a in res.attempts] == ["mock-cheap", "mock-cheap", "mock-backup"]


async def test_404_skips_retries_and_uses_backup_model() -> None:
    def error_hook(model: str, q: str, idx: int) -> LLMError | None:
        if model == "bad-model":
            return LLMError(
                "model missing", status_code=404, retryable=False, fallback_eligible=True, error_type="model_not_found"
            )
        return None

    client = FallbackLLMClient(
        MockLLMClient(error_hook=error_hook),
        backup_model="mock-backup",
        max_retries=3,
        base_delay_seconds=0.0,
    )
    res = await client.generate("hello", model="bad-model")
    assert res.model == "mock-backup"
    assert res.fallback_used is True
    assert res.retries == 0
    assert len(res.attempts) == 2


async def test_400_does_not_retry_or_fallback() -> None:
    inner = MockLLMClient(
        error_hook=lambda m, q, i: LLMError(
            "bad request", status_code=400, retryable=False, fallback_eligible=False, error_type="client_error"
        )
    )
    client = FallbackLLMClient(inner, backup_model="mock-backup", max_retries=3, base_delay_seconds=0.0)
    with pytest.raises(LLMError) as exc_info:
        await client.generate("bad", model="mock-cheap")
    assert exc_info.value.status_code == 400
    assert exc_info.value.retries_used == 0
    assert len(inner.calls) == 1


async def test_timeout_triggers_fallback_to_backup() -> None:
    class SlowOnceClient:
        provider_name = "mock"

        async def generate(self, question: str, *, model: str, **kwargs):  # type: ignore[no-untyped-def]
            if model == "mock-cheap":
                await asyncio.sleep(1.0)
            return LLMResult(answer="backup ok", model=model, provider="mock", prompt_tokens=5, completion_tokens=3)

        async def aclose(self) -> None:
            return None

    client = FallbackLLMClient(
        SlowOnceClient(),
        backup_model="mock-backup",
        max_retries=0,
        timeout_seconds=0.05,
    )
    res = await client.generate("slow?", model="mock-cheap")
    assert res.model == "mock-backup"
    assert res.fallback_used is True
    assert res.attempts[0].error_type == "timeout"


async def test_gemini_client_parses_response_and_thinking_tokens() -> None:
    seen_headers: dict[str, str] = {}
    seen_url = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_url
        seen_url = str(request.url)
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "42"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 3,
                    "thoughtsTokenCount": 10,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = GeminiClient("AIzaSySuperSecretValue1234567890", http_client=http_client)
        res = await client.generate("meaning?", model="gemini-2.5-flash")

    assert res.answer == "42"
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 3
    assert res.thinking_tokens == 10
    assert "key=" not in seen_url
    assert seen_headers.get("x-goog-api-key") == "AIzaSySuperSecretValue1234567890"


async def test_gemini_client_detects_daily_quota_exhaustion() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = GeminiClient("AIzaSySuperSecretValue1234567890", http_client=hc)
        with pytest.raises(LLMError) as exc_info:
            await client.generate("hi", model="gemini-2.5-flash-lite")

    assert exc_info.value.error_type == "daily_quota_exhausted"
    assert exc_info.value.retryable is False
    assert exc_info.value.fallback_eligible is False
