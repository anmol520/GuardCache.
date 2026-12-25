"""FastAPI application factory and HTTP endpoints."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from app.cache.embeddings import Embedder, GeminiEmbedder, HashingEmbedder, TfidfEmbedder
from app.cache.semantic_cache import (
    CacheBackend,
    MemoryCacheBackend,
    RedisCacheBackend,
    SemanticCache,
)
from app.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.fallback import FallbackLLMClient
from app.llm.gemini import GeminiClient
from app.llm.mock import MockLLMClient
from app.pricing import PricingTable
from app.ratelimit.limiter import MemoryRateLimiter, RateLimiter, RedisRateLimiter
from app.routing.classifier import DifficultyRouter
from app.schemas import AskRequest, AskResponse, HealthResponse, StatsResponse
from app.security import ApiKeyVerifier, redact_secrets, require_api_key
from app.service import GatewayService
from app.storage.database import Database
from app.storage.stats import RequestLogRepository

logger = logging.getLogger("llm_gateway")


def _build_embedder(settings: Settings) -> Embedder:
    if settings.embedder_backend == "gemini":
        key = settings.get_gemini_api_key()
        if not key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDER_BACKEND=gemini")
        return GeminiEmbedder(
            key,
            model=settings.embedding_model,
            base_url=settings.gemini_base_url,
        )
    if settings.embedder_backend == "tfidf":
        artifact = Path(settings.embedder_artifact_path)
        if artifact.exists():
            return TfidfEmbedder.load(artifact)
        logger.warning(
            "TF-IDF embedder artifact %s not found; using HashingEmbedder fallback.", artifact
        )
    return HashingEmbedder()


def create_app(
    settings: Settings | None = None,
    *,
    llm_client_override: LLMClient | None = None,
    cache_backend_override: CacheBackend | None = None,
    rate_limiter_override: RateLimiter | None = None,
    embedder_override: Embedder | None = None,
    router_override: DifficultyRouter | None = None,
) -> FastAPI:
    """Create configured FastAPI instance with optional dependency injection for tests."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        redis_client: Redis | None = None
        if (
            cache_backend_override is None and cfg.cache_backend == "redis"
        ) or (
            rate_limiter_override is None and cfg.rate_limit_backend == "redis"
        ):
            redis_client = Redis.from_url(cfg.redis_url, decode_responses=False)

        db = Database(cfg.database_url)
        await db.init_schema()

        pricing = PricingTable(overrides=cfg.get_pricing_overrides())
        logs = RequestLogRepository(
            db.session_factory,
            pricing=pricing,
            baseline_strong_model=cfg.baseline_strong_model,
        )

        # LLM client
        if llm_client_override is not None:
            inner_llm: LLMClient = llm_client_override
        elif cfg.llm_provider == "mock":
            inner_llm = MockLLMClient()
        else:
            api_key = cfg.get_gemini_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY must be set in .env when LLM_PROVIDER=gemini")
            inner_llm = GeminiClient(api_key, base_url=cfg.gemini_base_url)

        fallback_llm = FallbackLLMClient(
            inner_llm,
            backup_model=cfg.backup_model,
            max_retries=cfg.llm_max_retries,
            base_delay_seconds=cfg.llm_retry_base_delay_seconds,
            max_delay_seconds=cfg.llm_retry_max_delay_seconds,
            timeout_seconds=cfg.llm_timeout_seconds,
        )

        # Router
        router = router_override or DifficultyRouter.load(
            cfg.router_artifact_path,
            cheap_model=cfg.cheap_model,
            strong_model=cfg.strong_model,
            threshold_override=cfg.router_threshold,
        )

        # Semantic cache
        embedder = embedder_override or _build_embedder(cfg)
        if cache_backend_override is not None:
            cache_backend: CacheBackend = cache_backend_override
        elif cfg.cache_backend == "redis":
            if redis_client is None:
                raise RuntimeError("Redis client was not initialized for CACHE_BACKEND=redis")
            cache_backend = RedisCacheBackend(redis_client)
        else:
            cache_backend = MemoryCacheBackend()

        cache = SemanticCache(
            backend=cache_backend,
            embedder=embedder,
            similarity_threshold=cfg.cache_similarity_threshold,
            ttl_seconds=cfg.cache_ttl_seconds,
            max_entries=cfg.cache_max_entries,
            polarity_guard=cfg.cache_polarity_guard,
            prompt_version=cfg.cache_prompt_version,
        )

        # Rate limiter
        if rate_limiter_override is not None:
            rate_limiter: RateLimiter = rate_limiter_override
        elif cfg.rate_limit_backend == "redis":
            if redis_client is None:
                raise RuntimeError("Redis client was not initialized for RATE_LIMIT_BACKEND=redis")
            rate_limiter = RedisRateLimiter(
                redis_client,
                max_requests=cfg.rate_limit_requests,
                window_seconds=cfg.rate_limit_window_seconds,
            )
        else:
            rate_limiter = MemoryRateLimiter(
                max_requests=cfg.rate_limit_requests,
                window_seconds=cfg.rate_limit_window_seconds,
            )

        app.state.settings = cfg
        app.state.db = db
        app.state.redis = redis_client
        app.state.api_key_verifier = ApiKeyVerifier(
            cfg.get_gateway_api_keys(),
            required=cfg.require_api_key,
        )
        app.state.service = GatewayService(
            llm=fallback_llm,
            router=router,
            cache=cache,
            rate_limiter=rate_limiter,
            logs=logs,
            pricing=pricing,
            cache_enabled=cfg.cache_enabled,
            default_max_tokens=cfg.llm_max_output_tokens,
            default_temperature=cfg.llm_temperature,
        )

        try:
            yield
        finally:
            await fallback_llm.aclose()
            if isinstance(embedder, GeminiEmbedder):
                await embedder.aclose()
            if redis_client is not None:
                await redis_client.aclose()
            await db.close()

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="Cost- and reliability-focused FastAPI LLM gateway.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # Never log headers (contains X-API-Key) or raw request bodies.
        logger.info("%s %s -> %d (%.1fms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        secret = cfg.get_gemini_api_key()
        safe = redact_secrets(f"{type(exc).__name__}", (secret,) if secret else ())
        logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, safe)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health(request: Request) -> HealthResponse:
        db_ok = await request.app.state.db.ping()
        svc: GatewayService = request.app.state.service
        cache_ok = await svc.cache.ping()
        rl_ok = await svc.rate_limiter.ping()
        overall = "ok" if (db_ok and cache_ok and rl_ok) else "degraded"
        return HealthResponse(
            status=overall,
            provider=svc.llm.provider_name,
            database="ok" if db_ok else "error",
            cache="ok" if cache_ok else "error",
            rate_limiter="ok" if rl_ok else "error",
            router_loaded=svc.router.is_loaded,
        )

    @app.post("/ask", response_model=AskResponse, tags=["gateway"])
    async def ask(
        payload: AskRequest,
        request: Request,
        api_key_hash: str = Depends(require_api_key),
    ) -> AskResponse:
        svc: GatewayService = request.app.state.service
        return await svc.ask(payload, api_key_hash=api_key_hash)

    @app.get("/stats", response_model=StatsResponse, tags=["ops"])
    async def stats(
        request: Request,
        window_hours: int | None = Query(default=None, ge=1, le=24 * 365),
        _api_key_hash: str = Depends(require_api_key),
    ) -> StatsResponse:
        svc: GatewayService = request.app.state.service
        return await svc.logs.get_stats(window_hours=window_hours)

    return app


app = create_app()
