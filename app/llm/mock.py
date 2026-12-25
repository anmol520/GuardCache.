"""Deterministic mocked LLM client for pytest and clearly labelled mock runs."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable

from app.llm.base import LLMError, LLMResult


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


class MockLLMClient:
    """Offline mock LLM client.

    Never presents responses as real Gemini output (provider='mock').
    Supports injecting scripted errors per call or per model for fallback tests.
    """

    provider_name = "mock"

    def __init__(
        self,
        *,
        responder: Callable[[str, str], str] | None = None,
        error_hook: Callable[[str, str, int], LLMError | None] | None = None,
        cheap_latency_ms: float = 0.0,
        strong_latency_ms: float = 0.0,
    ) -> None:
        self._responder = responder
        self._error_hook = error_hook
        self._cheap_latency_ms = cheap_latency_ms
        self._strong_latency_ms = strong_latency_ms
        self.calls: list[tuple[str, str]] = []

    async def generate(
        self,
        question: str,
        *,
        model: str,
        system_prompt: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 20.0,
    ) -> LLMResult:
        attempt_idx = len(self.calls)
        self.calls.append((model, question))

        if self._error_hook is not None:
            injected = self._error_hook(model, question, attempt_idx)
            if injected is not None:
                raise injected

        is_cheap = "lite" in model or "cheap" in model
        delay_ms = self._cheap_latency_ms if is_cheap else self._strong_latency_ms
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)

        if self._responder is not None:
            answer = self._responder(question, model)
        else:
            digest = hashlib.sha256(f"{model}:{question}".encode()).hexdigest()[:6]
            answer = f"[MOCK:{model}:{digest}] Answer to: {question}"

        prompt_tokens = _approx_tokens(f"{system_prompt or ''} {question}")
        completion_tokens = _approx_tokens(answer)
        reported_latency = delay_ms if delay_ms > 0 else (18.0 if is_cheap else 65.0)

        return LLMResult(
            answer=answer,
            model=model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=0,
            latency_ms=reported_latency,
        )

    async def aclose(self) -> None:
        return None
