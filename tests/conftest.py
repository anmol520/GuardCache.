"""Shared pytest fixtures using mocked LLM and isolated in-memory / SQLite backends."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.cache.embeddings import HashingEmbedder
from app.cache.semantic_cache import MemoryCacheBackend
from app.config import Settings
from app.llm.mock import MockLLMClient
from app.main import create_app
from app.ratelimit.limiter import MemoryRateLimiter
from app.routing.classifier import DifficultyRouter

TEST_API_KEY = "test-gateway-key-12345"
TEST_GEMINI_SECRET = "AIzaSyFakeSecretKeyDoNotLeak1234567890"


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "gateway_test.sqlite"
    return Settings(
        gemini_api_key=TEST_GEMINI_SECRET,
        llm_provider="mock",
        cheap_model="mock-cheap",
        strong_model="mock-strong",
        backup_model="mock-backup",
        baseline_strong_model="mock-strong",
        gateway_api_keys=TEST_API_KEY,
        require_api_key=True,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        cache_backend="memory",
        cache_enabled=True,
        cache_similarity_threshold=0.82,
        cache_polarity_guard=True,
        rate_limit_backend="memory",
        rate_limit_requests=50,
        rate_limit_window_seconds=60,
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.0,
        llm_retry_max_delay_seconds=0.0,
        router_artifact_path=str(tmp_path / "nonexistent_router.joblib"),
    )


@pytest.fixture()
def mock_llm() -> MockLLMClient:
    return MockLLMClient()


@pytest.fixture()
def client(test_settings: Settings, mock_llm: MockLLMClient) -> Iterator[TestClient]:
    app = create_app(
        test_settings,
        llm_client_override=mock_llm,
        cache_backend_override=MemoryCacheBackend(),
        rate_limiter_override=MemoryRateLimiter(
            max_requests=test_settings.rate_limit_requests,
            window_seconds=test_settings.rate_limit_window_seconds,
        ),
        embedder_override=HashingEmbedder(),
        router_override=DifficultyRouter(
            pipeline=None,
            cheap_model=test_settings.cheap_model,
            strong_model=test_settings.strong_model,
            threshold=0.50,
        ),
    )
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def auth_headers() -> dict[str, str]:
    return {"X-API-Key": TEST_API_KEY}
