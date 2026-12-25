"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed gateway configuration. Secrets use SecretStr to prevent accidental printing."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Secrets & provider
    gemini_api_key: SecretStr | None = Field(default=None, description="Google Gemini API key.")
    llm_provider: Literal["gemini", "mock"] = "gemini"

    # Configurable model names (verify with `python -m scripts.check_models`)
    cheap_model: str = "gemini-3.1-flash-lite"
    strong_model: str = "gemini-3-flash-preview"
    backup_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    baseline_strong_model: str = "gemini-3-flash-preview"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model_pricing_json: str = ""

    # Gateway authentication (comma-separated keys)
    gateway_api_keys: SecretStr = SecretStr("dev-local-key-change-me")
    require_api_key: bool = True

    # Rate limiting
    rate_limit_backend: Literal["redis", "memory"] = "redis"
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # Difficulty router
    router_artifact_path: str = "models/router.joblib"
    router_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # Semantic cache
    cache_backend: Literal["redis", "memory"] = "redis"
    cache_enabled: bool = True
    cache_similarity_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_entries: int = Field(default=2000, ge=1)
    cache_polarity_guard: bool = True
    cache_prompt_version: str = "v1"
    embedder_backend: Literal["gemini", "hashing", "tfidf"] = "gemini"
    embedder_artifact_path: str = "models/embedder.joblib"

    # Persistence
    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5433/llm_gateway"
    redis_url: str = "redis://localhost:6379/0"

    # Fallback & generation parameters
    llm_timeout_seconds: float = Field(default=35.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=8)
    llm_retry_base_delay_seconds: float = Field(default=0.5, ge=0.0)
    llm_retry_max_delay_seconds: float = Field(default=8.0, ge=0.0)
    llm_max_output_tokens: int = Field(default=1536, ge=1, le=8192)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Input limits
    max_question_chars: int = Field(default=8000, ge=10)
    max_system_prompt_chars: int = Field(default=2000, ge=10)

    # Observability
    log_level: str = "INFO"
    environment: str = "development"

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def get_gemini_api_key(self) -> str | None:
        if self.gemini_api_key is None:
            return None
        raw = self.gemini_api_key.get_secret_value().strip()
        return raw or None

    def get_gateway_api_keys(self) -> list[str]:
        raw = self.gateway_api_keys.get_secret_value()
        return [k.strip() for k in raw.split(",") if k.strip()]

    def get_pricing_overrides(self) -> dict[str, dict[str, float]]:
        if not self.model_pricing_json.strip():
            return {}
        parsed = json.loads(self.model_pricing_json)
        if not isinstance(parsed, dict):
            raise ValueError("MODEL_PRICING_JSON must be a JSON object mapping model -> {input, output}")
        return parsed


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
