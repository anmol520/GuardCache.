"""Pluggable text embedders for semantic caching."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Protocol

import httpx
import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

from app.security import redact_secrets


class Embedder(Protocol):
    name: str

    async def embed(self, text: str) -> list[float]: ...


def cosine_similarity(vec_a: list[float] | np.ndarray, vec_b: list[float] | np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors (returns 0.0 on zero norm)."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class TfidfEmbedder:
    """Local TF-IDF + char/word cosine embedder fitted strictly on training questions."""

    name = "tfidf"

    def __init__(self, vectorizer: TfidfVectorizer) -> None:
        self._vectorizer = vectorizer

    @classmethod
    def fit(cls, corpus: list[str]) -> TfidfEmbedder:
        vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
            max_features=2048,
        )
        vec.fit(corpus)
        return cls(vec)

    async def embed(self, text: str) -> list[float]:
        mat = self._vectorizer.transform([text])
        arr = mat.toarray()[0].astype(np.float32)
        return [round(float(x), 6) for x in arr]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._vectorizer, target)

    @classmethod
    def load(cls, path: str | Path) -> TfidfEmbedder:
        return cls(joblib.load(Path(path)))


class HashingEmbedder:
    """Stateless L2-normalized HashingVectorizer embedder (handles arbitrary OOV text)."""

    name = "hashing"

    def __init__(self, n_features: int = 1024) -> None:
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            lowercase=True,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

    async def embed(self, text: str) -> list[float]:
        mat = self._vectorizer.transform([text])
        arr = mat.toarray()[0].astype(np.float32)
        return [round(float(x), 6) for x in arr]


class GeminiEmbedder:
    """Async Gemini embedding API client using x-goog-api-key header."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-embedding-001",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder")
        self._api_key = api_key.strip()
        self._model = model.removeprefix("models/")
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)

    async def embed(self, text: str) -> list[float]:
        url = f"{self._base_url}/models/{self._model}:embedContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        body = {"model": f"models/{self._model}", "content": {"parts": [{"text": text}]}}
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = await self._client.post(
                    url, headers=headers, json=body, timeout=self._timeout
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    raw = resp.text.lower()
                    if "per day" in raw or "perday" in raw or "daily" in raw:
                        raise RuntimeError(
                            redact_secrets(
                                f"Gemini embedding daily quota exhausted (429): {resp.text[:300]}",
                                (self._api_key,),
                            )
                        )
                    retry_after = resp.headers.get("Retry-After")
                    delay = min(15.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(10.0, 1.0 * (2**attempt))
                    await asyncio.sleep(delay)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        redact_secrets(
                            f"Gemini embedding HTTP {resp.status_code}: {resp.text[:300]}",
                            (self._api_key,),
                        )
                    )
                values = (resp.json().get("embedding") or {}).get("values") or []
                return [float(v) for v in values]
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 3:
                    await asyncio.sleep(min(8.0, 1.0 * (2**attempt)))
                    continue
        raise RuntimeError(
            redact_secrets(f"Gemini embedding request failed: {last_exc}", (self._api_key,))
        ) from last_exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class CachingEmbedder:
    """Disk-backed wrapper caching embeddings by SHA-256 of (embedder_name, model, text)."""

    def __init__(self, inner: Embedder, cache_path: str | Path, *, model_tag: str = "") -> None:
        self._inner = inner
        self._path = Path(cache_path)
        self._tag = f"{inner.name}:{model_tag}"
        self._data: dict[str, list[float]] = {}
        if self._path.exists():
            try:
                loaded = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except json.JSONDecodeError:
                self._data = {}

    @property
    def name(self) -> str:
        return self._inner.name

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._tag}::{text}".encode()).hexdigest()

    async def embed(self, text: str) -> list[float]:
        key = self._key(text)
        if key in self._data:
            return self._data[key]
        vec = await self._inner.embed(text)
        self._data[key] = vec
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data), encoding="utf-8")
        return vec

    async def aclose(self) -> None:
        aclose = getattr(self._inner, "aclose", None)
        if aclose is not None:
            await aclose()
