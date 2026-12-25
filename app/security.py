"""API key verification, hashing, and secret redaction utilities."""

from __future__ import annotations

import hashlib
import hmac
import re

from fastapi import Header, HTTPException, Request, status

_KEY_QUERY_RE = re.compile(r"([?&](?:key|api_key)=)[^&\s]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_GOOGLE_KEY_RE = re.compile(r"(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_.]{20,})")


def hash_api_key(api_key: str) -> str:
    """Return full SHA-256 hex digest for constant-time comparisons."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def short_key_id(api_key: str) -> str:
    """Return non-reversible 12-char key identifier safe for logs and DB rows."""
    return hash_api_key(api_key)[:12]


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys and bearer tokens from error strings or logs."""
    cleaned = _KEY_QUERY_RE.sub(r"\1<REDACTED>", text)
    cleaned = _BEARER_RE.sub(r"\1<REDACTED>", cleaned)
    cleaned = _GOOGLE_KEY_RE.sub("<REDACTED_KEY>", cleaned)
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "<REDACTED>")
    return cleaned


class ApiKeyVerifier:
    """Constant-time API key checker storing only SHA-256 digests."""

    def __init__(self, valid_keys: list[str], required: bool = True) -> None:
        self._digests = [hash_api_key(k) for k in valid_keys if k]
        self._required = required

    def verify(self, presented_key: str | None) -> str:
        """Validate presented key and return its safe short hash ID."""
        if not self._required:
            return short_key_id(presented_key or "anonymous")
        if not presented_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-API-Key header",
            )
        candidate_digest = hash_api_key(presented_key)
        matched = False
        # Compare against every digest without early exit to avoid timing leakage.
        for stored_digest in self._digests:
            if hmac.compare_digest(candidate_digest, stored_digest):
                matched = True
        if not matched:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
            )
        return candidate_digest[:12]


async def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """FastAPI dependency returning the authenticated caller's short key hash."""
    verifier: ApiKeyVerifier = request.app.state.api_key_verifier
    return verifier.verify(x_api_key)
