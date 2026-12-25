"""Tests for semantic cache similarity, TTL, scoping, and polarity guard."""

from __future__ import annotations

import asyncio

from app.cache.embeddings import HashingEmbedder
from app.cache.guard import check_cache_safety
from app.cache.semantic_cache import MemoryCacheBackend, SemanticCache


def test_polarity_guard_blocks_lookalike_opposites() -> None:
    opposites = [
        ("How do I enable two-factor authentication?", "How do I disable two-factor authentication?"),
        ("How to allow inbound traffic on port 443?", "How to deny inbound traffic on port 443?"),
        ("Command to encrypt a file with openssl", "Command to decrypt a file with openssl"),
        ("Sort query results in ascending order", "Sort query results in descending order"),
        ("What does HTTP 401 mean?", "What does HTTP 403 mean?"),
        ("How to add a user to the admin group?", "How to remove a user from the admin group?"),
        ("Should I cache authenticated responses?", "Should I not cache authenticated responses?"),
        ("Configure S3 bucket as public", "Configure S3 bucket as private"),
    ]
    for q1, q2 in opposites:
        res = check_cache_safety(q1, q2)
        assert not res.allowed, f"Expected guard to block: {q1!r} vs {q2!r}"
        assert res.reason is not None


def test_polarity_guard_allows_safe_paraphrases() -> None:
    safe_pairs = [
        ("How do I enable two-factor authentication?", "Steps to enable two-factor authentication in account"),
        ("What does HTTP 401 mean?", "Explain the meaning of HTTP 401 status code"),
        ("Compare TCP vs UDP protocols", "What is the difference between TCP and UDP?"),
    ]
    for q1, q2 in safe_pairs:
        res = check_cache_safety(q1, q2)
        assert res.allowed, f"Expected guard to allow: {q1!r} vs {q2!r} (got {res.reason})"


async def test_semantic_cache_hit_and_guard_block() -> None:
    cache = SemanticCache(
        backend=MemoryCacheBackend(),
        embedder=HashingEmbedder(),
        similarity_threshold=0.70,
        ttl_seconds=60,
        polarity_guard=True,
    )
    await cache.store(
        "How do I enable two-factor authentication in nginx?",
        "Add the MFA module and enable it.",
        model="mock-cheap",
    )

    hit = await cache.lookup("Steps to enable two-factor authentication in nginx?")
    assert hit.hit is True
    assert hit.model == "mock-cheap"

    blocked = await cache.lookup("How do I disable two-factor authentication in nginx?")
    assert blocked.hit is False
    assert blocked.guard_blocked is True
    assert blocked.guard_reason == "polarity_conflict:enable_vs_disable"


async def test_semantic_cache_disabled_guard_demonstrates_wrong_hit() -> None:
    cache = SemanticCache(
        backend=MemoryCacheBackend(),
        embedder=HashingEmbedder(),
        similarity_threshold=0.70,
        ttl_seconds=60,
        polarity_guard=False,
    )
    await cache.store(
        "How do I enable two-factor authentication in nginx?",
        "Enable MFA.",
        model="mock-cheap",
    )
    wrong = await cache.lookup("How do I disable two-factor authentication in nginx?")
    assert wrong.hit is True  # Demonstrates why similarity alone fails!


async def test_semantic_cache_scope_and_ttl() -> None:
    cache = SemanticCache(
        backend=MemoryCacheBackend(),
        embedder=HashingEmbedder(),
        similarity_threshold=0.80,
        ttl_seconds=1,
    )
    await cache.store("Define JWT", "JSON Web Token", model="mock-cheap", system_prompt="be brief")
    other_scope = await cache.lookup("Define JWT", system_prompt="be verbose")
    assert other_scope.hit is False

    same_scope = await cache.lookup("Define JWT", system_prompt="be brief")
    assert same_scope.hit is True

    await asyncio.sleep(1.05)
    expired = await cache.lookup("Define JWT", system_prompt="be brief")
    assert expired.hit is False
