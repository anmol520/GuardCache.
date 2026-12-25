"""Request logging repository and /stats aggregation helpers."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.pricing import PricingTable
from app.schemas import ModelStats, StatsResponse
from app.security import redact_secrets
from app.storage.models import RequestLog


def compute_percentile(values: list[float], pct: float) -> float:
    """Return percentile (0..100) rounded to 2 decimals, or 0.0 when empty."""
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 2)


class RequestLogRepository:
    """Writes structured request logs and computes /stats summaries."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        pricing: PricingTable,
        baseline_strong_model: str,
    ) -> None:
        self._session_factory = session_factory
        self._pricing = pricing
        self._baseline_model = baseline_strong_model

    async def record(
        self,
        *,
        request_id: str,
        api_key_hash: str,
        question: str,
        status_code: int,
        provider: str,
        model: str,
        route_tier: str,
        route_probability_hard: float | None,
        cache_status: str,
        cache_similarity: float | None,
        cache_guard_blocked: bool,
        prompt_tokens: int,
        completion_tokens: int,
        thinking_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float,
        fallback_used: bool,
        retries: int,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        q_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
        preview = redact_secrets(question.replace("\n", " ").strip())[:160]
        safe_err = redact_secrets(error_message)[:500] if error_message else None
        row = RequestLog(
            request_id=request_id,
            api_key_hash=api_key_hash,
            question_hash=q_hash,
            question_preview=preview,
            status_code=status_code,
            provider=provider,
            model=model,
            route_tier=route_tier,
            route_probability_hard=route_probability_hard,
            cache_status=cache_status,
            cache_similarity=cache_similarity,
            cache_guard_blocked=cache_guard_blocked,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=prompt_tokens + completion_tokens + thinking_tokens,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=round(estimated_cost_usd, 8),
            fallback_used=fallback_used,
            retries=retries,
            error_type=error_type,
            error_message=safe_err,
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()

    async def get_stats(self, *, window_hours: int | None = None) -> StatsResponse:
        stmt = select(RequestLog)
        if window_hours is not None:
            cutoff = datetime.now(UTC) - timedelta(hours=window_hours)
            stmt = stmt.where(RequestLog.created_at >= cutoff)
        async with self._session_factory() as session:
            rows = list((await session.execute(stmt)).scalars().all())

        total = len(rows)
        rate_limited = sum(1 for r in rows if r.status_code == 429)
        succeeded = sum(1 for r in rows if 200 <= r.status_code < 300)
        failed = sum(1 for r in rows if r.status_code >= 400 and r.status_code != 429)

        cache_hits = sum(1 for r in rows if r.cache_status == "HIT")
        cache_misses = sum(1 for r in rows if r.cache_status == "MISS")
        cache_bypasses = sum(1 for r in rows if r.cache_status == "BYPASS")
        cache_eligible = cache_hits + cache_misses
        cache_hit_rate = round(cache_hits / cache_eligible, 4) if cache_eligible else 0.0

        ok_rows = [r for r in rows if 200 <= r.status_code < 300]
        fallback_count = sum(1 for r in ok_rows if r.fallback_used)
        fallback_rate = round(fallback_count / len(ok_rows), 4) if ok_rows else 0.0
        total_retries = sum(r.retries for r in rows)

        billed_rows = [r for r in ok_rows if r.cache_status != "HIT"]
        total_prompt = sum(r.prompt_tokens for r in billed_rows)
        total_completion = sum(r.completion_tokens for r in billed_rows)
        total_tokens = sum(r.total_tokens for r in billed_rows)
        total_cost = round(sum(r.estimated_cost_usd for r in ok_rows), 8)
        avg_cost = round(total_cost / len(ok_rows), 8) if ok_rows else 0.0

        # Estimate what the same successful requests would have cost on always-strong (without cache).
        # Cache HIT rows store approximate avoided token counts for baseline comparison only;
        # total_tokens above counts only actual billed tokens on non-HIT calls.
        baseline_cost = 0.0
        for r in ok_rows:
            baseline_cost += self._pricing.estimate_cost_usd(
                self._baseline_model,
                r.prompt_tokens,
                r.completion_tokens,
                r.thinking_tokens,
            )
        baseline_cost = round(baseline_cost, 8)
        savings_usd = round(max(0.0, baseline_cost - total_cost), 8)
        savings_pct = round((savings_usd / baseline_cost) * 100.0, 2) if baseline_cost > 0 else 0.0

        latencies = [r.latency_ms for r in ok_rows]
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

        by_model_map: dict[str, list[RequestLog]] = {}
        for r in ok_rows:
            by_model_map.setdefault(r.model, []).append(r)
        by_model = [
            ModelStats(
                model=model,
                requests=len(m_rows),
                avg_latency_ms=round(sum(x.latency_ms for x in m_rows) / len(m_rows), 2),
                total_tokens=sum(x.total_tokens for x in m_rows if x.cache_status != "HIT"),
                total_estimated_cost_usd=round(sum(x.estimated_cost_usd for x in m_rows), 8),
            )
            for model, m_rows in sorted(by_model_map.items())
        ]

        return StatsResponse(
            window_hours=window_hours,
            total_requests=total,
            successful_requests=succeeded,
            failed_requests=failed,
            rate_limited_requests=rate_limited,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            cache_bypasses=cache_bypasses,
            cache_hit_rate=cache_hit_rate,
            fallback_count=fallback_count,
            fallback_rate=fallback_rate,
            total_retries=total_retries,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_tokens=total_tokens,
            total_estimated_cost_usd=total_cost,
            avg_estimated_cost_usd=avg_cost,
            baseline_strong_model=self._baseline_model,
            estimated_baseline_cost_usd=baseline_cost,
            estimated_savings_usd=savings_usd,
            estimated_savings_pct=savings_pct,
            latency_p50_ms=compute_percentile(latencies, 50),
            latency_p95_ms=compute_percentile(latencies, 95),
            latency_p99_ms=compute_percentile(latencies, 99),
            latency_avg_ms=avg_latency,
            by_model=by_model,
        )
