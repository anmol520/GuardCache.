"""Pydantic v2 API schemas for LLM Gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000, description="User question text.")
    system_prompt: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional system instruction; scopes cache keys.",
    )
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    bypass_cache: bool = False
    force_tier: Literal["cheap", "strong"] | None = None

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class TokenUsage(BaseModel):
    prompt: int = 0
    completion: int = 0
    thinking: int = 0
    total: int = 0


class AttemptInfo(BaseModel):
    model: str
    outcome: Literal["ok", "error"]
    status_code: int | None = None
    error_type: str | None = None
    latency_ms: float


class AskResponse(BaseModel):
    request_id: str
    answer: str
    model: str
    provider: str
    route_tier: Literal["cheap", "strong", "cache", "forced"]
    route_probability_hard: float | None = None
    cache_status: Literal["HIT", "MISS", "BYPASS", "DISABLED"]
    cache_similarity: float | None = None
    cache_guard_blocked: bool = False
    cache_guard_reason: str | None = None
    tokens: TokenUsage
    latency_ms: float
    estimated_cost_usd: float
    fallback_used: bool = False
    retries: int = 0
    attempts: list[AttemptInfo] = Field(default_factory=list)


class ModelStats(BaseModel):
    model: str
    requests: int
    avg_latency_ms: float
    total_tokens: int
    total_estimated_cost_usd: float


class StatsResponse(BaseModel):
    window_hours: int | None = None
    total_requests: int
    successful_requests: int
    failed_requests: int
    rate_limited_requests: int
    cache_hits: int
    cache_misses: int
    cache_bypasses: int
    cache_hit_rate: float
    fallback_count: int
    fallback_rate: float
    total_retries: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_usd: float
    avg_estimated_cost_usd: float
    baseline_strong_model: str
    estimated_baseline_cost_usd: float
    estimated_savings_usd: float
    estimated_savings_pct: float
    cost_note: str = "All costs and savings are estimates based on configured per-1M-token rates."
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_avg_ms: float
    by_model: list[ModelStats]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    provider: str
    database: Literal["ok", "error"]
    cache: Literal["ok", "error"]
    rate_limiter: Literal["ok", "error"]
    router_loaded: bool
