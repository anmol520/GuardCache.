"""Tests for request logging, pricing calculation, percentiles, and /stats."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.pricing import PricingTable
from app.storage.stats import compute_percentile


def test_pricing_includes_thinking_tokens() -> None:
    table = PricingTable()
    # gemini-2.5-flash: $0.30/1M in, $2.50/1M out (thinking billed as output)
    cost = table.estimate_cost_usd("gemini-2.5-flash", prompt_tokens=1_000_000, completion_tokens=0, thinking_tokens=1_000_000)
    assert cost == pytest_approx(2.80)


def pytest_approx(expected: float, tol: float = 1e-6) -> float:
    class Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, float | int) and abs(float(other) - expected) <= tol

    return Approx()  # type: ignore[return-value]


def test_compute_percentile_empty_and_values() -> None:
    assert compute_percentile([], 95) == 0.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 50) == 30.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95) > 80.0


def test_stats_reflects_hits_misses_cost_savings_and_models(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    # 1 cheap miss + 1 cache hit + 1 forced strong bypass
    r1 = client.post("/ask", headers=auth_headers, json={"question": "What is DNS?"})
    r2 = client.post("/ask", headers=auth_headers, json={"question": "What is DNS?"})
    r3 = client.post(
        "/ask",
        headers=auth_headers,
        json={"question": "Define REST", "bypass_cache": True, "force_tier": "strong"},
    )
    assert r1.status_code == r2.status_code == r3.status_code == 200

    stats = client.get("/stats", headers=auth_headers).json()
    assert stats["total_requests"] == 3
    assert stats["successful_requests"] == 3
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 1
    assert stats["cache_bypasses"] == 1
    assert stats["cache_hit_rate"] == 0.5
    assert stats["estimated_baseline_cost_usd"] > stats["total_estimated_cost_usd"]
    assert stats["estimated_savings_usd"] > 0
    assert stats["estimated_savings_pct"] > 0
    # total_tokens counts only billed (non-HIT) calls
    assert stats["total_tokens"] == r1.json()["tokens"]["total"] + r3.json()["tokens"]["total"]
    models = {m["model"] for m in stats["by_model"]}
    assert "mock-cheap" in models
    assert "cache:mock-cheap" in models
    assert "mock-strong" in models
