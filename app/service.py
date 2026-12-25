"""Core gateway orchestrator: rate limit -> cache -> route -> LLM fallback -> log."""

from __future__ import annotations

import time
import uuid

from fastapi import HTTPException, status

from app.cache.semantic_cache import SemanticCache
from app.llm.base import LLMError
from app.llm.fallback import FallbackLLMClient
from app.pricing import PricingTable
from app.ratelimit.limiter import RateLimiter
from app.routing.classifier import DifficultyRouter
from app.schemas import AskRequest, AskResponse, AttemptInfo, TokenUsage
from app.storage.stats import RequestLogRepository


class GatewayService:
    """Orchestrates a single /ask request cleanly with injected collaborators."""

    def __init__(
        self,
        *,
        llm: FallbackLLMClient,
        router: DifficultyRouter,
        cache: SemanticCache,
        rate_limiter: RateLimiter,
        logs: RequestLogRepository,
        pricing: PricingTable,
        cache_enabled: bool = True,
        default_max_tokens: int = 512,
        default_temperature: float = 0.0,
    ) -> None:
        self.llm = llm
        self.router = router
        self.cache = cache
        self.rate_limiter = rate_limiter
        self.logs = logs
        self.pricing = pricing
        self.cache_enabled = cache_enabled
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature

    async def ask(self, req: AskRequest, *, api_key_hash: str) -> AskResponse:
        request_id = uuid.uuid4().hex
        start = time.perf_counter()

        # 1. Rate limit BEFORE cache lookup or upstream LLM calls.
        rl = await self.rate_limiter.check(api_key_hash)
        if not rl.allowed:
            latency_ms = (time.perf_counter() - start) * 1000.0
            await self.logs.record(
                request_id=request_id,
                api_key_hash=api_key_hash,
                question=req.question,
                status_code=429,
                provider=self.llm.provider_name,
                model="none",
                route_tier="none",
                route_probability_hard=None,
                cache_status="BYPASS",
                cache_similarity=None,
                cache_guard_blocked=False,
                prompt_tokens=0,
                completion_tokens=0,
                thinking_tokens=0,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                fallback_used=False,
                retries=0,
                error_type="rate_limited",
                error_message=f"Rate limit exceeded ({rl.limit} req/window)",
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(rl.retry_after_seconds)},
            )

        # 2. Semantic cache lookup (when enabled and not bypassed).
        cache_status = "DISABLED"
        cache_sim: float | None = None
        guard_blocked = False
        guard_reason: str | None = None

        if self.cache_enabled:
            if req.bypass_cache:
                cache_status = "BYPASS"
            else:
                lookup = await self.cache.lookup(req.question, system_prompt=req.system_prompt)
                cache_sim = lookup.similarity
                guard_blocked = lookup.guard_blocked
                guard_reason = lookup.guard_reason
                if lookup.hit and lookup.answer is not None:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    # Record 0 actual tokens charged on hit; estimate baseline tokens for savings reporting.
                    approx_prompt = max(1, len(f"{req.system_prompt or ''} {req.question}".split()) * 4 // 3)
                    approx_comp = max(1, len(lookup.answer.split()) * 4 // 3)
                    await self.logs.record(
                        request_id=request_id,
                        api_key_hash=api_key_hash,
                        question=req.question,
                        status_code=200,
                        provider=self.llm.provider_name,
                        model=f"cache:{lookup.model}",
                        route_tier="cache",
                        route_probability_hard=None,
                        cache_status="HIT",
                        cache_similarity=lookup.similarity,
                        cache_guard_blocked=False,
                        prompt_tokens=approx_prompt,
                        completion_tokens=approx_comp,
                        thinking_tokens=0,
                        latency_ms=latency_ms,
                        estimated_cost_usd=0.0,
                        fallback_used=False,
                        retries=0,
                    )
                    return AskResponse(
                        request_id=request_id,
                        answer=lookup.answer,
                        model=lookup.model or "cache",
                        provider=self.llm.provider_name,
                        route_tier="cache",
                        route_probability_hard=None,
                        cache_status="HIT",
                        cache_similarity=lookup.similarity,
                        cache_guard_blocked=False,
                        cache_guard_reason=None,
                        tokens=TokenUsage(prompt=0, completion=0, thinking=0, total=0),
                        latency_ms=latency_ms,
                        estimated_cost_usd=0.0,
                        fallback_used=False,
                        retries=0,
                        attempts=[],
                    )
                cache_status = "MISS"

        # 3. Route to cheap or strong model (unless forced).
        if req.force_tier == "cheap":
            route_tier = "forced"
            selected_model = self.router.cheap_model
            prob_hard: float | None = None
        elif req.force_tier == "strong":
            route_tier = "forced"
            selected_model = self.router.strong_model
            prob_hard = None
        else:
            decision = self.router.route(req.question)
            route_tier = decision.tier
            selected_model = decision.model
            prob_hard = decision.probability_hard

        # 4. Call LLM with timeout, retries, backoff, and backup model fallback.
        try:
            result = await self.llm.generate(
                req.question,
                model=selected_model,
                system_prompt=req.system_prompt,
                max_tokens=req.max_tokens or self.default_max_tokens,
                temperature=(
                    self.default_temperature if req.temperature is None else req.temperature
                ),
            )
        except LLMError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            http_status = (
                status.HTTP_429_TOO_MANY_REQUESTS
                if exc.status_code == 429
                else status.HTTP_502_BAD_GATEWAY
            )
            if exc.error_type == "timeout":
                http_status = status.HTTP_504_GATEWAY_TIMEOUT
            await self.logs.record(
                request_id=request_id,
                api_key_hash=api_key_hash,
                question=req.question,
                status_code=http_status,
                provider=self.llm.provider_name,
                model=selected_model,
                route_tier=route_tier,
                route_probability_hard=prob_hard,
                cache_status=cache_status,
                cache_similarity=cache_sim,
                cache_guard_blocked=guard_blocked,
                prompt_tokens=0,
                completion_tokens=0,
                thinking_tokens=0,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                fallback_used=any(a.model != selected_model for a in exc.attempts),
                retries=exc.retries_used,
                error_type=exc.error_type,
                error_message=str(exc),
            )
            raise HTTPException(
                status_code=http_status,
                detail=f"Upstream LLM failed ({exc.error_type})",
            ) from exc

        # 5. Store successful answer in semantic cache (unless bypassed or disabled).
        if self.cache_enabled and not req.bypass_cache:
            await self.cache.store(
                req.question,
                result.answer,
                model=result.model,
                system_prompt=req.system_prompt,
            )

        cost_usd = self.pricing.estimate_cost_usd(
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            result.thinking_tokens,
        )
        total_latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        await self.logs.record(
            request_id=request_id,
            api_key_hash=api_key_hash,
            question=req.question,
            status_code=200,
            provider=result.provider,
            model=result.model,
            route_tier=route_tier,
            route_probability_hard=prob_hard,
            cache_status=cache_status,
            cache_similarity=cache_sim,
            cache_guard_blocked=guard_blocked,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            thinking_tokens=result.thinking_tokens,
            latency_ms=total_latency_ms,
            estimated_cost_usd=cost_usd,
            fallback_used=result.fallback_used,
            retries=result.retries,
        )

        return AskResponse(
            request_id=request_id,
            answer=result.answer,
            model=result.model,
            provider=result.provider,
            route_tier=route_tier,
            route_probability_hard=prob_hard,
            cache_status=cache_status,
            cache_similarity=cache_sim,
            cache_guard_blocked=guard_blocked,
            cache_guard_reason=guard_reason,
            tokens=TokenUsage(
                prompt=result.prompt_tokens,
                completion=result.completion_tokens,
                thinking=result.thinking_tokens,
                total=result.prompt_tokens + result.completion_tokens + result.thinking_tokens,
            ),
            latency_ms=total_latency_ms,
            estimated_cost_usd=cost_usd,
            fallback_used=result.fallback_used,
            retries=result.retries,
            attempts=[
                AttemptInfo(
                    model=a.model,
                    outcome=a.outcome,  # type: ignore[arg-type]
                    status_code=a.status_code,
                    error_type=a.error_type,
                    latency_ms=a.latency_ms,
                )
                for a in result.attempts
            ],
        )
