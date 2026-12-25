"""Async httpx client for the Google Gemini REST API.

Uses the x-goog-api-key header (never ?key=... query strings) so API keys cannot
leak into httpx URL logs or tracebacks.
"""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from app.llm.base import LLMError, LLMResult
from app.security import redact_secrets

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_DAILY_QUOTA_RE = re.compile(
    r"(per\s*day|perday|daily\s*limit|requestsperday|rpd)",
    re.IGNORECASE,
)
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"([0-9.]+)s"')


def _parse_retry_after(header_value: str | None, body_text: str = "") -> float | None:
    if header_value:
        try:
            return max(0.0, float(header_value.strip()))
        except ValueError:
            pass
    match = _RETRY_DELAY_RE.search(body_text)
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            pass
    return None


def _is_daily_quota_error(body_text: str, retry_after: float | None) -> bool:
    if _DAILY_QUOTA_RE.search(body_text):
        return True
    if retry_after is not None and retry_after >= 300.0:
        return True
    return False


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        block_reason = (payload.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise LLMError(
                f"Gemini returned no candidates (blockReason={block_reason})",
                retryable=False,
                fallback_eligible=False,
                error_type="content_blocked",
            )
        raise LLMError(
            "Gemini returned empty candidates list",
            retryable=True,
            fallback_eligible=True,
            error_type="empty_response",
        )
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [part.get("text", "") for part in parts if isinstance(part, dict) and part.get("text")]
    return "\n".join(texts).strip()


class GeminiClient:
    """Async Gemini API client using httpx."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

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
        clean_model = model.removeprefix("models/")
        url = f"{self._base_url}/models/{clean_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": question}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        start = time.perf_counter()
        try:
            response = await self._client.post(
                url,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(timeout_seconds, connect=min(5.0, timeout_seconds)),
            )
        except httpx.TimeoutException as exc:
            raise LLMError(
                redact_secrets(f"Gemini request timed out after {timeout_seconds:.1f}s", (self._api_key,)),
                retryable=True,
                fallback_eligible=True,
                error_type="timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise LLMError(
                redact_secrets(f"Gemini network error: {type(exc).__name__}", (self._api_key,)),
                retryable=True,
                fallback_eligible=True,
                error_type="network_error",
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0

        if response.status_code >= 400:
            code = response.status_code
            raw_text = response.text
            safe_detail = redact_secrets(raw_text[:400], (self._api_key,))
            retry_after = _parse_retry_after(response.headers.get("Retry-After"), raw_text)
            if code == 429 and _is_daily_quota_error(raw_text, retry_after):
                raise LLMError(
                    f"Gemini daily quota exhausted (HTTP 429): {safe_detail}",
                    status_code=code,
                    retryable=False,
                    fallback_eligible=False,
                    retry_after_seconds=retry_after,
                    error_type="daily_quota_exhausted",
                )
            if code in RETRYABLE_STATUS_CODES:
                raise LLMError(
                    f"Gemini HTTP {code}: {safe_detail}",
                    status_code=code,
                    retryable=True,
                    fallback_eligible=True,
                    retry_after_seconds=retry_after,
                    error_type="rate_limited" if code == 429 else "upstream_error",
                )
            if code == 404:
                # Model missing/deprecated -> no point retrying same model, try backup model.
                raise LLMError(
                    f"Gemini model '{clean_model}' unavailable (HTTP 404): {safe_detail}",
                    status_code=code,
                    retryable=False,
                    fallback_eligible=True,
                    error_type="model_not_found",
                )
            # Deterministic 4xx (400/401/403) -> fail fast, don't retry or spam backup.
            raise LLMError(
                f"Gemini HTTP {code}: {safe_detail}",
                status_code=code,
                retryable=False,
                fallback_eligible=False,
                error_type="client_error",
            )

        payload = response.json()
        answer = _extract_gemini_text(payload)
        usage = payload.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        thinking_tokens = int(usage.get("thoughtsTokenCount") or 0)

        return LLMResult(
            answer=answer,
            model=clean_model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            latency_ms=round(latency_ms, 2),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
