"""Check which Gemini models the key in .env can access (never prints the key)."""

from __future__ import annotations

import asyncio
import sys

import httpx

from app.config import get_settings
from app.security import redact_secrets


async def check_models() -> int:
    settings = get_settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set in .env or environment.")
        print("Copy .env.example to .env, add GEMINI_API_KEY=..., and re-run this script.")
        return 1

    base_url = settings.gemini_base_url.rstrip("/")
    headers = {"x-goog-api-key": api_key}
    models: list[dict[str, object]] = []
    page_token: str | None = None

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            while True:
                params = {"pageSize": 100}
                if page_token:
                    params["pageToken"] = page_token
                resp = await client.get(f"{base_url}/models", headers=headers, params=params)
                if resp.status_code >= 400:
                    safe = redact_secrets(resp.text[:300], (api_key,))
                    print(f"ERROR: Gemini /models returned HTTP {resp.status_code}: {safe}")
                    return 2
                data = resp.json()
                models.extend(data.get("models") or [])
                page_token = data.get("nextPageToken")
                if not page_token:
                    break
    except httpx.HTTPError as exc:
        print(f"ERROR: Network failure querying Gemini /models: {redact_secrets(str(exc), (api_key,))}")
        return 2

    gen_models: set[str] = set()
    embed_models: set[str] = set()
    for m in models:
        name = str(m.get("name", "")).removeprefix("models/")
        methods = set(m.get("supportedGenerationMethods") or [])  # type: ignore[arg-type]
        if "generateContent" in methods:
            gen_models.add(name)
        if "embedContent" in methods:
            embed_models.add(name)

    print(f"Accessible generateContent models ({len(gen_models)}):")
    for name in sorted(gen_models):
        print(f"  - {name}")

    print(f"\nAccessible embedContent models ({len(embed_models)}):")
    for name in sorted(embed_models):
        print(f"  - {name}")

    print("\nConfigured model check:")
    checks = [
        ("CHEAP_MODEL", settings.cheap_model, gen_models),
        ("STRONG_MODEL", settings.strong_model, gen_models),
        ("BACKUP_MODEL", settings.backup_model, gen_models),
        ("EMBEDDING_MODEL", settings.embedding_model, embed_models),
    ]
    missing = 0
    for env_name, model_name, available in checks:
        clean = model_name.removeprefix("models/")
        ok = clean in available
        status = "OK" if ok else "NOT FOUND"
        if not ok:
            missing += 1
        print(f"  {env_name}={clean} -> {status}")

    return 0 if missing == 0 else 3


def main() -> None:
    sys.exit(asyncio.run(check_models()))


if __name__ == "__main__":
    main()
