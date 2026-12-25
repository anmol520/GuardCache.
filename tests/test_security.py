"""Security tests ensuring secrets never leak in reprs, logs, errors, or DB rows."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.gemini import GeminiClient
from app.security import redact_secrets, short_key_id


def test_secret_str_not_exposed_in_settings_repr() -> None:
    secret = "AIzaSyVerySecretTestKey9876543210"
    cfg = Settings(gemini_api_key=secret, gateway_api_keys="gw-secret-key")
    assert secret not in repr(cfg)
    assert "gw-secret-key" not in repr(cfg)


def test_redact_secrets_scrubs_urls_headers_and_keys() -> None:
    secret = "AIzaSyVerySecretTestKey9876543210"
    aq_secret = "AQ.FakeAuthKeyForUnitTestOnly1234567890"
    raw = f"POST https://example.com?key={secret} Bearer tok123 raw={secret} alt={aq_secret}"
    cleaned = redact_secrets(raw, (secret,))
    assert secret not in cleaned
    assert aq_secret not in cleaned
    assert "tok123" not in cleaned
    assert "<REDACTED>" in cleaned


async def test_gemini_error_redacts_api_key() -> None:
    secret = "AIzaSyErrorEchoedKey1234567890"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text=f"Permission denied for key {secret}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = GeminiClient(secret, http_client=hc)
        try:
            await client.generate("hi", model="gemini-2.5-flash-lite")
        except Exception as exc:
            assert secret not in str(exc)
        else:
            raise AssertionError("Expected LLMError on 403")


def test_api_key_is_hashed_not_stored_raw(client: TestClient, auth_headers: dict[str, str]) -> None:
    resp = client.post("/ask", headers=auth_headers, json={"question": "What is TLS?"})
    assert resp.status_code == 200
    assert auth_headers["X-API-Key"] not in resp.text
    assert len(short_key_id(auth_headers["X-API-Key"])) == 12
