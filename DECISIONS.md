# Architecture & Design Decisions (DECISIONS.md)

This document records the engineering decisions made while building **LLM Gateway** end to end.

---

## ADR-001: Project Location & Python Runtime
- **Decision:** Use Python 3.13 via `uv` (`>=3.11` compatible in `pyproject.toml`), located at `C:\Users\HP\.gemini\antigravity\scratch\llm-gateway`.
- **Why:** Python 3.15 is installed as the Windows default, which lags prebuilt scientific binary wheels; `uv` already has CPython 3.13.15 installed with stable wheels for `scikit-learn`, `numpy`, `asyncpg`, and `pydantic`.

## ADR-002: FastAPI + Clean Service Layer (`GatewayService`)
- **Decision:** Isolate orchestration inside `app/service.py` (`GatewayService`) using injected interfaces (`LLMClient`, `Router`, `SemanticCache`, `RateLimiter`, `RequestLogRepository`).
- **Why:** Keeps HTTP routing (`app/main.py`) thin and enables deterministic unit tests with mocked LLMs and in-memory/SQLite backends without monkeypatching internals.

## ADR-003: Gemini Client Uses `x-goog-api-key` Header + Async `httpx`
- **Decision:** Send `GEMINI_API_KEY` via the `x-goog-api-key` HTTP header rather than the `?key=` query parameter, store it in Pydantic `SecretStr`, and pass explicit timeouts on every `httpx.AsyncClient` request.
- **Why:** Query parameters routinely leak into `httpx`, proxy, and exception logs. `SecretStr` also prevents accidental printing via `repr(settings)`.
- **Model Discovery:** Default model names (`gemini-2.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-embedding-001`) are fully configurable via `.env`. `scripts/check_models.py` queries `/v1beta/models` to verify what the configured key can actually access.

## ADR-004: Difficulty Router — TF-IDF + Handcrafted Complexity Features + LogisticRegression
- **Decision:** Combine word n-gram TF-IDF (`(1, 2)`, fitted **strictly** on `data/train.jsonl`) with lightweight structural/domain features (word count, character count, code/math symbols, question clauses, reasoning/comparison/debugging keywords) fed into a class-balanced `LogisticRegression`.
- **Why:**
  - Zero external API latency (<1 ms) and zero extra token cost per request.
  - Produces calibrated probabilities `p_hard`, allowing threshold tuning (`ROUTER_THRESHOLD`) on `train.jsonl` cross-validation rather than hardcoding 0.5.
  - Transparent and easy to inspect/debug vs. a black-box neural router on a small dataset.
- **Trade-off:** A bag-of-n-grams + linear model may miss subtle semantic difficulty cues outside the training vocabulary; documented in `README.md` limitations.

## ADR-005: Semantic Cache With Open-Vocab Hashing + Polarity/Negation Guard
- **Decision:** Default local embedder is `hashing` (`HashingVectorizer(ngram_range=(1, 2), norm="l2", alternate_sign=False)`) paired with a deterministic **Polarity & Entity Guard** (`app/cache/guard.py`, toggleable via `CACHE_POLARITY_GUARD`). `tfidf` and `gemini` embeddings remain pluggable via `EMBEDDER_BACKEND`.
- **Why Open-Vocab `hashing` Beat Closed-Vocab `tfidf`:** During our first evaluation (`mock_full_v1`), a `TfidfVectorizer` fitted strictly on 72 training questions dropped unseen technical nouns on the held-out test set (`CDN`, `TLS`, `CSRF`, `CRUD`, `No Content`, `Not Found`) as OOV, collapsing distinct questions onto shared boilerplate (`"what does <OOV> stand for"` → cosine similarity `1.000`, causing 9/14 wrong cache hits!). Stateless `HashingVectorizer` preserves unseen nouns without leaking test vocabulary, and `scripts/tune.py` now checks **unrelated base-to-base collisions** in addition to paraphrase and trap pairs.
- **Why the Polarity Guard Exists:** Pure cosine similarity (whether TF-IDF, hashing, or dense neural embeddings) scores antonym pairs like *"How do I enable X?"* vs *"How do I disable X?"* at 0.70–0.96 similarity, causing catastrophic **wrong cache hits**. The guard extracts opposing polarity markers (e.g., `enable`/`disable`, `allow`/`deny`, `add`/`remove`, `public`/`private`, `min`/`max`, `401`/`403`, negation tokens, numeric literals/versions) and blocks cache reuse when conflicting signals are detected.
- **Cache Scoping:** Cache entries are partitioned by a SHA-256 hash of `(system_prompt, prompt_version)` so different system instructions never contaminate each other.
- **Note on Evaluation:** We evaluate `routing_with_cache` both with and without the guard (ablation diagnostic) to prove empirically why similarity thresholding alone is insufficient on lookalike pairs.

## ADR-006: Redis Storage for Cache & Rate Limiting (With Memory Adapter for Tests)
- **Decision:** Use Redis (`redis.asyncio`) as the primary backend for both the semantic cache (JSON + float32-compatible vector list under namespaced keys with TTL and bounded LRU/size eviction) and the rate limiter (atomic Lua script implementing a fixed-window counter with `INCR` + `EXPIRE` and retry-after calculation). Provide explicit in-memory implementations (`CACHE_BACKEND=memory`, `RATE_LIMIT_BACKEND=memory`) for unit tests and Docker-less dev.
- **Why:** No silent fallback in production mode — if `CACHE_BACKEND=redis` and Redis is unreachable, startup health checks surface it clearly. Atomic Lua avoids the classic `INCR` then crash before `EXPIRE` race condition that leaves permanent rate-limit locks.
- **Redis Scaling Trade-off:** Storing vectors in Redis and scanning up to `CACHE_MAX_ENTRIES` in Python is simple and portable for ~2,000 entries without requiring Redis Stack/RediSearch modules. For >50k entries, switch to pgvector, Redis Stack HNSW, or Qdrant.

## ADR-007: Postgres Request Logging + SQLite Test Compatibility
- **Decision:** Use SQLAlchemy 2.0 async ORM (`app/storage/models.py`) targeting PostgreSQL (`postgresql+asyncpg://...`) in Docker Compose and `.env.example`, while supporting `sqlite+aiosqlite://` when explicitly passed in `DATABASE_URL` during pytest.
- **Why:** Keeps schema definitions unified, supports async non-blocking writes, and allows full DB + `/stats` integration tests in CI/local environments without requiring a running Postgres server.

## ADR-008: Fallback Policy (Timeout, Retry + Jitter, Retry-After, Backup Model)
- **Decision:** Wrap the `LLMClient` with `FallbackLLMClient`:
  - Per-attempt timeout via `httpx` + `asyncio.wait_for`.
  - Retry only transient failures (`429`, `500`, `502`, `503`, `504`, timeout, connect/network errors) with exponential backoff + jitter.
  - Honor numeric `Retry-After` headers, capped at `LLM_RETRY_MAX_DELAY_SECONDS`.
  - On exhausted retries (or `404` model-not-found on the primary model), switch to `BACKUP_MODEL` (skipping if identical to the failed model).
  - Do **not** retry deterministic client errors (`400`, `401`, `403`).
- **Why:** Avoids retry storms on invalid prompts/keys while maximizing reliability during transient rate limits or regional hiccups. Note: `thinking` tokens (when returned in `thoughtsTokenCount` by Gemini 2.5+) are counted in billable output tokens for cost estimation.

## ADR-009: Auth, Constant-Time Key Check, and Rate Limiting Order
- **Decision:** Require `X-API-Key` on `/ask` and `/stats`, verify against configured keys using `hmac.compare_digest` (against SHA-256 digests so comparison length never leaks), and store only a truncated SHA-256 prefix (`key_hash`) in request logs. Apply rate limiting **before** cache lookup or LLM calls, and log `429` rejections as well so `/stats` reflects throttled traffic.
- **Why:** Prevents unauthenticated abuse, timing side channels, and accidental leakage of client API keys in Postgres logs.

## ADR-010: Cost Estimation Transparency
- **Decision:** Maintain configurable USD per-1M-token rates in `app/pricing.py` (overridable via `MODEL_PRICING_JSON`). Label all costs and baseline savings as **estimated**, since actual invoices depend on free-tier quotas, caching discounts, batch rates, and vendor pricing changes.
- **Thinking Tokens:** For Gemini responses containing `thoughtsTokenCount`, add those tokens to output cost because Google bills thinking tokens at the output token rate.

## ADR-011: Frozen Test Set & Deterministic Grading
- **Decision:** Create disjoint `data/train.jsonl` and `data/test.jsonl` datasets (72 rows each: easy/hard base questions, paraphrase probes, and adversarial lookalike traps). Run `scripts/freeze_test_set.py` to write `data/test.sha256` **before** running `scripts/tune.py`. Both `scripts/tune.py` and `eval/run_eval.py` assert that the test hash matches `data/test.sha256`.
- **Grading:** Use a transparent deterministic rubric (`eval/grader.py`) checking required facts (`expected_all` / `expected_any`, allowing morphological suffix matching on terms of length >= 4), forbidden polarity/wrong terms (`forbidden` with strict both-side word boundaries), and regex checks where needed. This avoids non-deterministic, biased LLM-as-judge noise and works offline; limitations vs semantic LLM grading are documented in `README.md`.
- **Router Tie-Breaker & Warning Fix:** When multiple `(C, threshold)` settings tie on CV utility, `scripts/tune.py` prefers the threshold closest to `0.50` for calibration margin. When multiple cache thresholds tie on paraphrase recall with zero trap wrong hits, it prefers the **highest** threshold to minimize unrelated-query collisions. `classifier.py` uses `alpha=1/C` on scikit-learn 1.10+ (falling back to `C` on older versions) to avoid deprecation warnings.

## ADR-012: Resumable Evaluation Harness & Honest Result Labelling
- **Decision:** Flush each `(mode, question_id)` result immediately to `eval/results/<run_id>/progress.jsonl`, support `--resume` / `--run-id`, `--limit N`, and `--rpm` pacing. Tag every run artifact explicitly as `MOCK`, `INCOMPLETE`, or `COMPLETE` based on provider and item coverage. Never present mock or partial runs as full real-world benchmarks.
- **Cache Replay on Resume:** When resuming `routing_with_cache`, seed the cache store from already-completed rows in `progress.jsonl` in exact sequential order so later items experience the same cache state as an uninterrupted run.
- **Paired Cost Savings on Partial Runs:** `eval/run_eval.py` compares each mode's cost against `always_strong` **only on overlapping evaluated question IDs** (`savings_paired_items`), avoiding nonsensical negative savings when a run stops mid-way due to daily quota limits.

## ADR-013: Live Gemini Model Migration (2.5 → 3.x)
- **Finding:** Although `GET /v1beta/models` listed `gemini-2.5-flash-lite`, `gemini-2.5-flash`, and `gemini-2.5-pro`, calling `generateContent` returned HTTP `404` (*"no longer available to new users"*). Meanwhile `gemini-3.5/3.6/3.7/3.8-flash` and `gemma-4-31b-it` timed out at `>20s`, `gemini-flash-latest` returned `503`, and `gemini-3.1-pro-preview` returned `429`.
- **Decision:** Configure verified live models:
  - `CHEAP_MODEL=gemini-3.1-flash-lite` (`200`, 0 thinking tokens, est. `$0.25/$1.50` per 1M)
  - `STRONG_MODEL=gemini-3-flash-preview` (`200`, thinking enabled, est. `$0.50/$3.00` per 1M)
  - `BACKUP_MODEL=gemini-3.5-flash-lite` (`200`, 0 thinking tokens, est. `$0.30/$2.50` per 1M — verified live failover on `always_strong/v2_e08`!)
  - `EMBEDDING_MODEL=gemini-embedding-001` (`200`, separate quota from `generateContent`)
- **Output Cap Bump:** Raised `LLM_MAX_OUTPUT_TOKENS` from `512` to `1536` because `gemini-3-flash-preview` consumes ~130–512 internal thinking tokens on top of its visible answer.

## ADR-014: Daily Quota Detection & Disk-Cached Gemini Embeddings
- **Decision:** Teach `GeminiClient` to detect daily-quota HTTP `429` messages (`PerDay`, `per day`, `daily limit`, `RequestsPerDay`, or `retryDelay >= 300s`) and raise `daily_quota_exhausted` (`retryable=False`, `fallback_eligible=False`). On short per-minute `429`s, `eval/run_eval.py` sleeps and resumes; on `daily_quota_exhausted`, it stops immediately, flushes `progress.jsonl`, and writes an `INCOMPLETE` summary.
- **Embedding Cache:** Added `CachingEmbedder` (`models/gemini_embed_cache.json`, gitignored) keyed by SHA-256 of `(embedder_name, model, text)` so tuning and resumed runs never re-bill identical texts.
- **Key Redaction Update:** Extended `redact_secrets()` regex to scrub `AQ.` prefixed keys in addition to `AIza...` keys.

## ADR-015: Docker Multi-Stage `PYTHONPATH`, `.dockerignore`, and Postgres Port 5433
- **Fixes Found Live:**
  1. `pip install --prefix=/install` placed packages under `/install/lib/python3.13/site-packages`, causing `ModuleNotFoundError: No module named 'uvicorn'` on startup. Fixed by adding `/install/lib/python3.13/site-packages` to `PYTHONPATH` in `Dockerfile`.
  2. Added `.dockerignore` so `.env`, `.venv`, and eval logs are never copied into Docker image layers.
  3. Mapped Postgres host port to `${POSTGRES_HOST_PORT:-5433}:5432` to avoid colliding with the local Windows `postgresql-x64-18` service on `5432`.

## ADR-016: Harder Frozen Test Set (`test-v2.jsonl`) Exposes Real Limitations
- **Decision:** Built and froze a second disjoint 60-item test set (`data/test-v2.jsonl`, `sha256=38820394ecdbe720...`) containing 10 wordy polite easy questions, 12 short tricky hard questions, 10 low-overlap semantic paraphrases, and 10 subtle traps (incl. `RBAC` vs `ABAC`, `git branch -d` vs `-D`, `SMTPS 465` vs `SMTP STARTTLS 587`).
- **Two Real Weaknesses Uncovered (Do Not Hide Them!):**
  1. **Router shortcut learning:** Trained on length-correlated `train.jsonl`, the router achieved `1.000` CV on `train.jsonl` yet dropped to **`36/60` (`60.0%`)** on `test-v2.jsonl` (`28/40` easy→cheap, `8/20` hard→strong): 9/10 wordy easy prompts routed to strong, and 11/12 short hard prompts routed to cheap.
  2. **Polarity guard blind spots on dense embeddings:** On `test-v2.jsonl` with `gemini-embedding-001` at `thr=0.90`, the guard cut wrong trap hits from **`5/10` → `2/10`**, blocking `enable`/`disable`, `allow`/`block`, `grant`/`revoke`, and numeric/negation traps. The 2 remaining slips were **`RBAC` vs `ABAC`** (`sim=0.9237`) and **`implicit TLS (SMTPS)` vs `STARTTLS`** (`sim=0.9451`) — unlisted acronym/protocol substitutions inside identical polite framing.

## ADR-017: Live Rubric Grading Audit Finding
- **Decision:** Keep `data/test-v2.jsonl` frozen and report **both** raw `deterministic_rubric_v1` scores and human-audited accuracy.
- **Finding:** Reading every failed answer in `gem_v2_full_v1` (`60/60 always_cheap`, `36/60 always_strong`) revealed **9 rubric false negatives** caused by helpful contrast/default explanations (e.g., `"301 vs. 302"` tripping `forbidden: ["302"]`, `"#log_min_duration_statement = -1"` tripping `forbidden: ["= -1"]`, or phrasing *"always-cheap"* as *"predicts 'Easy' for every single request"*) and **2 real truncations** on `always_strong` (`v2_h15`: `725+807t=1532`, `v2_h16`: `844+688t=1532`), proving Gemini 3 bills and truncates **thinking + visible tokens** against the same `maxOutputTokens` budget. Human-audited accuracy was `60/60` (`100%`) on `always_cheap` and `34/36` (`94.4%`, with 2 truncations) on `always_strong`.
