"""Semantic cache backed by Redis or an in-memory store for tests."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Protocol

from redis.asyncio import Redis

from app.cache.embeddings import Embedder, cosine_similarity
from app.cache.guard import check_cache_safety


@dataclass(frozen=True)
class CacheEntry:
    entry_id: str
    scope: str
    question: str
    answer: str
    model: str
    embedding: list[float]
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class CacheLookupResult:
    hit: bool
    answer: str | None = None
    model: str | None = None
    matched_question: str | None = None
    similarity: float | None = None
    guard_blocked: bool = False
    guard_reason: str | None = None


def build_cache_scope(system_prompt: str | None, prompt_version: str = "v1") -> str:
    raw = f"{prompt_version}::{(system_prompt or '').strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class CacheBackend(Protocol):
    async def list_entries(self, scope: str) -> list[CacheEntry]: ...
    async def put_entry(self, entry: CacheEntry, ttl_seconds: int, max_entries: int) -> None: ...
    async def clear(self) -> None: ...
    async def ping(self) -> bool: ...


class MemoryCacheBackend:
    """In-memory TTL + bounded LRU cache backend (used in pytest and memory dev mode)."""

    def __init__(self) -> None:
        self._scopes: dict[str, OrderedDict[str, CacheEntry]] = {}

    async def list_entries(self, scope: str) -> list[CacheEntry]:
        now = time.time()
        bucket = self._scopes.get(scope)
        if not bucket:
            return []
        expired = [k for k, v in bucket.items() if v.expires_at <= now]
        for key in expired:
            bucket.pop(key, None)
        return list(bucket.values())

    async def put_entry(self, entry: CacheEntry, ttl_seconds: int, max_entries: int) -> None:
        bucket = self._scopes.setdefault(entry.scope, OrderedDict())
        bucket[entry.entry_id] = entry
        bucket.move_to_end(entry.entry_id)
        while len(bucket) > max_entries:
            bucket.popitem(last=False)

    async def clear(self) -> None:
        self._scopes.clear()

    async def ping(self) -> bool:
        return True


class RedisCacheBackend:
    """Redis-backed semantic cache storing entries under namespaced hashes with TTL."""

    def __init__(self, redis_client: Redis, *, namespace: str = "llmgw:semcache") -> None:
        self._redis = redis_client
        self._namespace = namespace

    def _index_key(self, scope: str) -> str:
        return f"{self._namespace}:index:{scope}"

    def _entry_key(self, scope: str, entry_id: str) -> str:
        return f"{self._namespace}:item:{scope}:{entry_id}"

    async def list_entries(self, scope: str) -> list[CacheEntry]:
        index_key = self._index_key(scope)
        entry_ids = await self._redis.zrange(index_key, 0, -1)
        if not entry_ids:
            return []
        item_keys = [self._entry_key(scope, eid.decode() if isinstance(eid, bytes) else eid) for eid in entry_ids]
        raw_values = await self._redis.mget(item_keys)
        now = time.time()
        entries: list[CacheEntry] = []
        stale_ids: list[str] = []
        for eid, raw in zip(entry_ids, raw_values, strict=True):
            eid_str = eid.decode() if isinstance(eid, bytes) else eid
            if raw is None:
                stale_ids.append(eid_str)
                continue
            payload = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            entry = CacheEntry(**payload)
            if entry.expires_at <= now:
                stale_ids.append(eid_str)
                continue
            entries.append(entry)
        if stale_ids:
            await self._redis.zrem(index_key, *stale_ids)
        return entries

    async def put_entry(self, entry: CacheEntry, ttl_seconds: int, max_entries: int) -> None:
        index_key = self._index_key(scope=entry.scope)
        item_key = self._entry_key(entry.scope, entry.entry_id)
        payload = json.dumps(asdict(entry))
        pipe = self._redis.pipeline()
        pipe.set(item_key, payload, ex=ttl_seconds)
        pipe.zadd(index_key, {entry.entry_id: entry.created_at})
        pipe.expire(index_key, ttl_seconds)
        pipe.zcard(index_key)
        _, _, _, size = await pipe.execute()
        if size > max_entries:
            overflow = size - max_entries
            old_ids = await self._redis.zrange(index_key, 0, overflow - 1)
            if old_ids:
                old_keys = [
                    self._entry_key(entry.scope, oid.decode() if isinstance(oid, bytes) else oid)
                    for oid in old_ids
                ]
                await self._redis.delete(*old_keys)
                await self._redis.zrem(index_key, *old_ids)

    async def clear(self) -> None:
        cursor = 0
        pattern = f"{self._namespace}:*"
        while True:
            cursor, keys = await self._redis.scan(cursor=cursor, match=pattern, count=200)
            if keys:
                await self._redis.delete(*keys)
            if cursor == 0:
                break

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False


class SemanticCache:
    """Cosine-similarity cache with optional polarity/entity safety guard."""

    def __init__(
        self,
        *,
        backend: CacheBackend,
        embedder: Embedder,
        similarity_threshold: float = 0.86,
        ttl_seconds: int = 3600,
        max_entries: int = 2000,
        polarity_guard: bool = True,
        prompt_version: str = "v1",
    ) -> None:
        self._backend = backend
        self._embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.polarity_guard = polarity_guard
        self.prompt_version = prompt_version

    async def ping(self) -> bool:
        return await self._backend.ping()

    async def clear(self) -> None:
        await self._backend.clear()

    async def lookup(self, question: str, *, system_prompt: str | None = None) -> CacheLookupResult:
        scope = build_cache_scope(system_prompt, self.prompt_version)
        entries = await self._backend.list_entries(scope)
        if not entries:
            return CacheLookupResult(hit=False)

        # Fast exact-match path (case/whitespace normalized)
        norm_query = " ".join(question.lower().split())
        query_vec = await self._embedder.embed(question)

        best_entry: CacheEntry | None = None
        best_sim = -1.0
        for entry in entries:
            if " ".join(entry.question.lower().split()) == norm_query:
                return CacheLookupResult(
                    hit=True,
                    answer=entry.answer,
                    model=entry.model,
                    matched_question=entry.question,
                    similarity=1.0,
                )
            sim = cosine_similarity(query_vec, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is None or best_sim < self.similarity_threshold:
            return CacheLookupResult(
                hit=False,
                similarity=round(best_sim, 4) if best_entry is not None else None,
            )

        if self.polarity_guard:
            guard = check_cache_safety(question, best_entry.question)
            if not guard.allowed:
                return CacheLookupResult(
                    hit=False,
                    matched_question=best_entry.question,
                    similarity=round(best_sim, 4),
                    guard_blocked=True,
                    guard_reason=guard.reason,
                )

        return CacheLookupResult(
            hit=True,
            answer=best_entry.answer,
            model=best_entry.model,
            matched_question=best_entry.question,
            similarity=round(best_sim, 4),
        )

    async def store(
        self,
        question: str,
        answer: str,
        *,
        model: str,
        system_prompt: str | None = None,
    ) -> None:
        scope = build_cache_scope(system_prompt, self.prompt_version)
        now = time.time()
        norm = " ".join(question.lower().split())
        entry_id = hashlib.sha256(f"{scope}:{norm}".encode()).hexdigest()[:16]
        embedding = await self._embedder.embed(question)
        entry = CacheEntry(
            entry_id=entry_id,
            scope=scope,
            question=question,
            answer=answer,
            model=model,
            embedding=embedding,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        await self._backend.put_entry(entry, ttl_seconds=self.ttl_seconds, max_entries=self.max_entries)
