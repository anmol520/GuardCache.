"""Base LLM client protocol, result types, and structured errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class AttemptRecord:
    model: str
    outcome: str  # "ok" or "error"
    latency_ms: float
    status_code: int | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class LLMResult:
    answer: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int = 0
    latency_ms: float = 0.0
    fallback_used: bool = False
    retries: int = 0
    attempts: list[AttemptRecord] = field(default_factory=list)


class LLMError(Exception):
    """Structured LLM invocation failure with retry classification."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        fallback_eligible: bool = True,
        retry_after_seconds: float | None = None,
        error_type: str = "llm_error",
        retries_used: int = 0,
        attempts: list[AttemptRecord] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.retry_after_seconds = retry_after_seconds
        self.error_type = error_type
        self.retries_used = retries_used
        self.attempts = list(attempts) if attempts else []


class LLMClient(Protocol):
    provider_name: str

    async def generate(
        self,
        question: str,
        *,
        model: str,
        system_prompt: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 20.0,
    ) -> LLMResult: ...

    async def aclose(self) -> None: ...
