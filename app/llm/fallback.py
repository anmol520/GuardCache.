"""Fallback wrapper: timeout, retry with exponential backoff + jitter, and backup model."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable

from app.llm.base import AttemptRecord, LLMClient, LLMError, LLMResult


class FallbackLLMClient:
    """Wraps an LLMClient with retries, backoff, Retry-After handling, and backup model fallback."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        backup_model: str,
        max_retries: int = 2,
        base_delay_seconds: float = 0.5,
        max_delay_seconds: float = 8.0,
        timeout_seconds: float = 20.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._inner = inner
        self._backup_model = backup_model
        self._max_retries = max_retries
        self._base_delay = base_delay_seconds
        self._max_delay = max_delay_seconds
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    def _compute_backoff(self, retry_index: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self._max_delay)
        exp = min(self._max_delay, self._base_delay * (2**retry_index))
        return self._jitter(0.0, exp) if exp > 0 else 0.0

    async def generate(
        self,
        question: str,
        *,
        model: str,
        system_prompt: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        eff_timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        models_to_try = [model]
        if self._backup_model and self._backup_model != model:
            models_to_try.append(self._backup_model)

        attempts: list[AttemptRecord] = []
        retries_used = 0
        last_error: LLMError | None = None
        wall_start = time.perf_counter()

        for model_idx, candidate_model in enumerate(models_to_try):
            for retry_idx in range(self._max_retries + 1):
                attempt_start = time.perf_counter()
                try:
                    result = await asyncio.wait_for(
                        self._inner.generate(
                            question,
                            model=candidate_model,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            timeout_seconds=eff_timeout,
                        ),
                        timeout=eff_timeout + 0.5,
                    )
                    attempt_ms = (time.perf_counter() - attempt_start) * 1000.0
                    attempts.append(
                        AttemptRecord(
                            model=candidate_model,
                            outcome="ok",
                            latency_ms=round(attempt_ms, 2),
                        )
                    )
                    total_ms = (time.perf_counter() - wall_start) * 1000.0
                    reported_latency = (
                        result.latency_ms
                        if (self.provider_name == "mock" and len(attempts) == 1 and result.latency_ms > total_ms)
                        else round(total_ms, 2)
                    )
                    return LLMResult(
                        answer=result.answer,
                        model=result.model,
                        provider=result.provider,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        thinking_tokens=result.thinking_tokens,
                        latency_ms=reported_latency,
                        fallback_used=(model_idx > 0),
                        retries=retries_used,
                        attempts=attempts,
                    )
                except TimeoutError:
                    attempt_ms = (time.perf_counter() - attempt_start) * 1000.0
                    last_error = LLMError(
                        f"LLM call to '{candidate_model}' timed out after {eff_timeout:.1f}s",
                        retryable=True,
                        fallback_eligible=True,
                        error_type="timeout",
                    )
                    attempts.append(
                        AttemptRecord(
                            model=candidate_model,
                            outcome="error",
                            latency_ms=round(attempt_ms, 2),
                            error_type="timeout",
                        )
                    )
                except LLMError as exc:
                    attempt_ms = (time.perf_counter() - attempt_start) * 1000.0
                    last_error = exc
                    attempts.append(
                        AttemptRecord(
                            model=candidate_model,
                            outcome="error",
                            latency_ms=round(attempt_ms, 2),
                            status_code=exc.status_code,
                            error_type=exc.error_type,
                        )
                    )

                if not last_error.retryable:
                    # Non-retryable (e.g. 400/401/403 or 404). Break retry loop.
                    break
                if retry_idx < self._max_retries:
                    delay = self._compute_backoff(retry_idx, last_error.retry_after_seconds)
                    retries_used += 1
                    if delay > 0:
                        await self._sleep(delay)

            # Stop trying backup models if the error is non-fallback-eligible (e.g. invalid API key/bad request).
            if last_error is not None and not last_error.fallback_eligible:
                break

        if last_error is None:
            raise RuntimeError("FallbackLLMClient completed loop without result or error")
        last_error.retries_used = retries_used
        last_error.attempts = attempts
        raise last_error

    async def aclose(self) -> None:
        await self._inner.aclose()
