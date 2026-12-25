"""API contract tests for /health, /ask, validation, and cache flow."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.llm.mock import MockLLMClient


def test_health_endpoint_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["cache"] == "ok"
    assert body["rate_limiter"] == "ok"
    assert body["provider"] == "mock"


def test_ask_returns_full_schema_and_caches(
    client: TestClient, auth_headers: dict[str, str], mock_llm: MockLLMClient
) -> None:
    first = client.post(
        "/ask",
        headers=auth_headers,
        json={"question": "What HTTP status code means Unauthorized?"},
    )
    assert first.status_code == 200
    data1 = first.json()
    assert data1["provider"] == "mock"
    assert data1["model"] == "mock-cheap"
    assert data1["route_tier"] == "cheap"
    assert data1["cache_status"] == "MISS"
    assert data1["tokens"]["total"] > 0
    assert data1["estimated_cost_usd"] > 0
    assert data1["latency_ms"] >= 0
    assert data1["fallback_used"] is False
    assert len(mock_llm.calls) == 1

    second = client.post(
        "/ask",
        headers=auth_headers,
        json={"question": "What HTTP status code means Unauthorized?"},
    )
    assert second.status_code == 200
    data2 = second.json()
    assert data2["cache_status"] == "HIT"
    assert data2["route_tier"] == "cache"
    assert data2["cache_similarity"] == 1.0
    assert data2["estimated_cost_usd"] == 0.0
    assert data2["tokens"]["total"] == 0
    assert data2["answer"] == data1["answer"]
    assert len(mock_llm.calls) == 1  # No extra LLM call


def test_ask_bypass_cache_and_force_tier(
    client: TestClient, auth_headers: dict[str, str], mock_llm: MockLLMClient
) -> None:
    r1 = client.post(
        "/ask",
        headers=auth_headers,
        json={"question": "Define idempotency", "force_tier": "strong"},
    )
    assert r1.status_code == 200
    assert r1.json()["model"] == "mock-strong"
    assert r1.json()["route_tier"] == "forced"

    r2 = client.post(
        "/ask",
        headers=auth_headers,
        json={"question": "Define idempotency", "bypass_cache": True, "force_tier": "cheap"},
    )
    assert r2.status_code == 200
    assert r2.json()["cache_status"] == "BYPASS"
    assert r2.json()["model"] == "mock-cheap"
    assert len(mock_llm.calls) == 2


def test_ask_rejects_blank_question(client: TestClient, auth_headers: dict[str, str]) -> None:
    resp = client.post("/ask", headers=auth_headers, json={"question": "   "})
    assert resp.status_code == 422


def test_ask_routes_hard_question_to_strong_model(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    resp = client.post(
        "/ask",
        headers=auth_headers,
        json={
            "question": (
                "Compare distributed consensus trade-offs and design a solution "
                "to debug a deadlock and race condition under partition."
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "mock-strong"
    assert body["route_tier"] == "strong"
    assert body["route_probability_hard"] >= 0.5
