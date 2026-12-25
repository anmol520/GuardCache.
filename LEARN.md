# LEARN.md — Codebase Guide & 20 Interview Questions

This guide walks through every file in **LLM Gateway**, summarizes the key engineering decisions (full ADRs in [DECISIONS.md](DECISIONS.md)), and prepares 20 grounded interview Q&As.

---

## 1. File-by-File Map

### Root Config & Docs
| File | Purpose |
|------|---------|
| [pyproject.toml](pyproject.toml) | Python `>=3.11` package metadata, runtime/dev dependencies, `pytest` asyncio config, and `ruff` lint/isort rules. |
| [.env.example](.env.example) | Safe environment variable template (no real secrets). Documents every configurable model name, threshold, backend, and timeout. |
| [.gitignore](.gitignore) | Blocks `.env`, `.venv`, SQLite files, generated `models/*.joblib` artifacts, and caches from git. |
| [Dockerfile](Dockerfile) | Multi-stage slim Python 3.13 build running as non-root `appuser` with exec-form `CMD` (proper `SIGTERM` handling) and `/health` check. |
| [docker-compose.yml](docker-compose.yml) | Orchestrates `postgres:16-alpine`, `redis:7-alpine`, and `api` with healthchecks and persistent named volumes. |
| [DECISIONS.md](DECISIONS.md) | 12 ADRs capturing trade-offs, security choices, and the TF-IDF → Hashing embedder discovery. |
| [README.md](README.md) | Architecture diagram, setup steps, real CV/ablation results, clearly labelled mock eval results, and honest limitations. |

### Application (`app/`)
| File | Purpose |
|------|---------|
| [app/config.py](app/config.py) | Pydantic Settings reading `.env`. Stores `gemini_api_key` and `gateway_api_keys` as `SecretStr` so `repr(settings)` never leaks secrets. |
| [app/pricing.py](app/pricing.py) | Configurable per-1M-token USD estimates (`DEFAULT_PRICING` + `MODEL_PRICING_JSON` overrides). Bills `thinking_tokens` at output rate. |
| [app/schemas.py](app/schemas.py) | Pydantic v2 request/response contracts (`AskRequest`, `AskResponse`, `TokenUsage`, `AttemptInfo`, `StatsResponse`, `HealthResponse`). |
| [app/security.py](app/security.py) | Constant-time `ApiKeyVerifier` (`hmac.compare_digest` over SHA-256 digests), `short_key_id`, and `redact_secrets` regex scrubber. |
| [app/service.py](app/service.py) | `GatewayService.ask()` orchestrating the pipeline: rate limit → cache lookup → route → fallback LLM call → cache store → audit log. |
| [app/main.py](app/main.py) | FastAPI app factory with `lifespan` resource management (pooled clients, schema init, clean shutdown), request logging middleware, and `/health`, `/ask`, `/stats`. |
| [app/llm/base.py](app/llm/base.py) | `LLMClient` protocol, `LLMResult`, `AttemptRecord`, and `LLMError` (with `retryable`, `fallback_eligible`, `retry_after_seconds`, `retries_used`). |
| [app/llm/gemini.py](app/llm/gemini.py) | Async `httpx` Gemini REST client sending `x-goog-api-key` header (never `?key=` URL params), classifying HTTP status codes, and extracting `thoughtsTokenCount`. |
| [app/llm/mock.py](app/llm/mock.py) | Deterministic offline mock LLM (`provider="mock"`) supporting custom responders, scripted error injection, and simulated tier latencies. |
| [app/llm/fallback.py](app/llm/fallback.py) | `FallbackLLMClient` implementing per-attempt `asyncio.wait_for` timeout, exponential backoff + jitter, capped `Retry-After`, and `BACKUP_MODEL` failover. |
| [app/routing/features.py](app/routing/features.py) | `ComplexityFeatureExtractor` computing 10 numeric cues (word/char/sentence counts, reasoning keywords, code/SQL markers, constraint words). |
| [app/routing/classifier.py](app/routing/classifier.py) | `DifficultyRouter` (`FeatureUnion` of TF-IDF + scaled complexity features → class-balanced `LogisticRegression`) with save/load and sklearn 1.10 `alpha` compatibility. |
| [app/cache/embeddings.py](app/cache/embeddings.py) | `Embedder` protocol + `cosine_similarity`, stateless open-vocab `HashingEmbedder` (default), train-fitted `TfidfEmbedder`, and async `GeminiEmbedder`. |
| [app/cache/guard.py](app/cache/guard.py) | Deterministic `check_cache_safety()` blocking numeric/status mismatches (`401` vs `403`), negation flips, and ~45 antonym/technical pairs (`enable` vs `disable`). |
| [app/cache/semantic_cache.py](app/cache/semantic_cache.py) | `SemanticCache` with `MemoryCacheBackend` and `RedisCacheBackend` (sorted-set index + TTL + size cap), scoped by SHA-256 of `(prompt_version, system_prompt)`. |
| [app/ratelimit/limiter.py](app/ratelimit/limiter.py) | `MemoryRateLimiter` and `RedisRateLimiter` using an atomic Lua script (`INCR` + conditional `EXPIRE` + `TTL`) to prevent race-condition locks. |
| [app/storage/models.py](app/storage/models.py) | SQLAlchemy 2.0 `RequestLog` ORM table (portable across Postgres and SQLite; stores `api_key_hash`, never raw API keys). |
| [app/storage/database.py](app/storage/database.py) | Async SQLAlchemy engine (`pool_pre_ping=True` on Postgres), `init_schema()`, `ping()`, and `close()`. |
| [app/storage/stats.py](app/storage/stats.py) | `RequestLogRepository` writing redacted logs and aggregating `/stats` (billed tokens vs avoided cache tokens, P50/P95/P99 latency, estimated savings). |

### Data, Scripts & Evaluation (`data/`, `scripts/`, `eval/`)
| File | Purpose |
|------|---------|
| [data/train.jsonl](data/train.jsonl) | 72 labelled training rows (30 easy base, 24 hard base, 9 paraphrases, 9 adversarial traps). Used by `scripts/tune.py`. |
| [data/test.jsonl](data/test.jsonl) | 72 disjoint held-out test rows (24 easy base, 24 hard base, 12 paraphrases, 12 adversarial traps). Frozen via SHA-256. |
| [data/test-v2.jsonl](data/test-v2.jsonl) | 60 harder, varied disjoint test items (10 wordy easy, 12 short tricky hard, 10 low-overlap paraphrases, 10 subtle traps incl. `RBAC`/`ABAC`, `-d`/`-D`, `SMTPS`/`STARTTLS`). Frozen in [data/test-v2.sha256](data/test-v2.sha256). |
| [data/test.sha256](data/test.sha256) | Cryptographic freeze lockfile recording `data/test.jsonl` hash, count, and timestamp. |
| [scripts/check_models.py](scripts/check_models.py) | Queries Gemini `/v1beta/models` (paginated, header auth) and checks configured models are accessible. |
| [scripts/freeze_test_set.py](scripts/freeze_test_set.py) | `freeze` (refuses overwrite without `--force`) and `verify` commands enforcing test-set immutability. |
| [scripts/tune.py](scripts/tune.py) | 5-fold stratified CV router tuning on `base` train rows only + cache threshold sweep (`--embedder gemini\|hashing\|tfidf`) across paraphrases, traps, and 1,431 unrelated pairs. |
| [eval/grader.py](eval/grader.py) | Transparent deterministic rubric grader (`expected_all`, `expected_any`, `regex_all`, strict `forbidden` polarity disqualifiers). |
| [eval/run_eval.py](eval/run_eval.py) | Resumable evaluation runner (`--provider`, `--limit`, `--resume`, `--rpm`, `--include-guard-ablation`) stopping cleanly on daily quota and computing paired savings on partial runs. |

### Tests (`tests/`)
| File | Coverage |
|------|----------|
| [tests/conftest.py](tests/conftest.py) | Shared fixtures with `MockLLMClient`, SQLite temp DB, memory cache/limiter, and auth headers. |
| [tests/test_api.py](tests/test_api.py) | `/health`, `/ask` schema, cache miss → hit flow, `bypass_cache`, `force_tier`, validation, hard routing. |
| [tests/test_auth_ratelimit.py](tests/test_auth_ratelimit.py) | Missing/invalid `X-API-Key` 401s, `429` enforcement + logging, Redis Lua script verification. |
| [tests/test_cache.py](tests/test_cache.py) | Polarity guard blocks/allows, guard-off wrong-hit proof, system-prompt scoping, TTL expiration. |
| [tests/test_router.py](tests/test_router.py) | Feature extraction signals, router fit/save/load, threshold override behavior. |
| [tests/test_fallback.py](tests/test_fallback.py) | Transient retries + exponential backoff, capped `Retry-After`, backup failover, `404` skip-retry, `400` fail-fast, timeout fallback, Gemini `x-goog-api-key` + thinking tokens. |
| [tests/test_stats.py](tests/test_stats.py) | Thinking-token cost math, percentile math, `/stats` hit rate, billed tokens vs savings baseline. |
| [tests/test_security.py](tests/test_security.py) | `SecretStr` repr safety, secret redaction regex, error scrubbing, hashed API keys. |
| [tests/test_eval.py](tests/test_eval.py) | Rubric self-check (documenting frozen `te_h21`), train/test disjointness, forbidden-polarity failure, freeze tamper detection, `--limit` + `--resume` idempotency. |

---

## 2. Key Engineering Decisions (TL;DR)

1. **Header Auth Over Query Params** (`x-goog-api-key` + `SecretStr`) so Gemini keys never enter URL logs or tracebacks.
2. **Open-Vocab `HashingEmbedder` Over Closed-Vocab `TfidfEmbedder`** after discovering unseen nouns (`CDN`, `TLS`, `CSRF`) collapsed to `sim=1.0` boilerplate in `mock_full_v1`.
3. **Polarity Guard Alongside Cosine Similarity** because antonym pairs (`enable`/`disable`) still pass high similarity thresholds; ablation proved traps dropped from `9/12` → `0/12`.
4. **Atomic Redis Lua Rate Limiting** to eliminate `INCR`-then-crash-before-`EXPIRE` permanent lockouts, executed **before** cache lookup so throttled users cannot DOS cache scans.
5. **Freeze First, Tune on `base` Rows Only** using `data/test.sha256` and excluding paraphrases/traps from router CV folds so no pair leaks across folds.
6. **Billed Tokens vs Avoided Baseline Tokens** so `/stats` never double-counts cache hits as billed token usage while still estimating baseline savings accurately.

---

## 3. 20 Interview Questions & Answers

**Q1. Why put rate limiting *before* semantic cache lookup in `GatewayService.ask()`?**
> Even a cache hit consumes CPU (embedding + cosine similarity scan) and Redis I/O. Checking the rate limiter first ensures abusive or runaway clients are rejected immediately with `429` + `Retry-After`, protecting both upstream LLM quotas and internal cache latency, while still logging throttled events to Postgres for observability.

**Q2. Why did you send `GEMINI_API_KEY` in the `x-goog-api-key` header instead of `?key=...`?**
> Query parameters routinely end up in HTTP client debug logs, reverse-proxy access logs, APM traces, and exception messages. Putting the key in a header (plus storing it in Pydantic `SecretStr` and passing errors through `redact_secrets()`) drastically lowers accidental exposure risk.

**Q3. How do you verify gateway API keys without timing side channels or storing plaintext keys?**
> `ApiKeyVerifier` hashes configured keys with SHA-256 at startup and hashes the incoming `X-API-Key` per request. It compares fixed-length digests using `hmac.compare_digest` across all stored digests without early exit, so neither prefix matches nor key length leak timing information. Only a 12-char SHA-256 prefix (`api_key_hash`) is ever stored in Postgres.

**Q4. Why use a Lua script for Redis rate limiting instead of calling `INCR` then `EXPIRE` from Python?**
> Calling `INCR` and `EXPIRE` as two round trips is non-atomic: if the worker crashes or times out after `INCR` returns `1` and before `EXPIRE` runs, that key persists forever with no TTL, permanently locking out the client. Redis executes a Lua script atomically on its single command thread, guaranteeing `INCR` and conditional `EXPIRE` happen together.

**Q5. What is the weakness of fixed-window rate limiting, and how would you upgrade it?**
> Fixed windows allow up to 2x burst traffic across a boundary (e.g., 60 requests at `00:59` and 60 more at `01:00`). Upgrading to a Redis Lua **token bucket** or **sliding window counter** smooths bursts with `O(1)` memory per key, whereas a sliding window log gives exact enforcement at `O(requests)` memory.

**Q6. Why did `TfidfEmbedder` produce `sim = 1.0` between `"What does TLS stand for?"` and `"What does CDN stand for?"`?**
> Because it was fitted strictly on the 72 training questions, unseen test terms (`TLS`, `CDN`) were dropped as out-of-vocabulary (OOV). Only shared boilerplate tokens (`"what does stand for"`) survived, making two completely different questions identical vectors. Switching to stateless `HashingEmbedder` retains unseen nouns without leaking test vocabulary, and checking unrelated base-to-base collisions during tuning catches this failure mode early.

**Q7. Why isn't raising the cosine similarity threshold enough to stop wrong semantic cache hits?**
> Minimal-edit opposite pairs (*"enable backups"* vs *"disable backups"*, *"allow CORS"* vs *"block CORS"*) share almost identical meaning structure and score `0.93–0.96` even on dense `gemini-embedding-001` vectors. On `train.jsonl`, raising the threshold to **`0.96`** still allowed **`1/9` wrong trap hits** while collapsing paraphrase recall to **`3/9` (`33.3%`)**. On frozen `test-v2.jsonl` at `0.90`, `app/cache/guard.py` cut trap wrong hits from **`5/10` → `2/10`** while preserving `6/10` paraphrase hits.

**Q8. What are the remaining blind spots of your polarity guard?**
> Confirmed directly on live frozen `test-v2.jsonl` with `gemini-embedding-001`: our rule-based guard blocked `enable`/`disable`, `allow`/`block`, `grant`/`revoke`, and numeric/negation flips, but **missed 2/10 traps**: **`RBAC` vs `ABAC`** (`sim=0.9237`, unlisted acronym swap inside identical polite framing) and **`SMTPS` (implicit TLS) vs `SMTP` (STARTTLS)** (`sim=0.9451`, protocol distinction without numeric literals). Upgrades include an NLI cross-encoder / entailment check or structured entity-token diffing.

**Q9. How do you prevent cross-tenant or cross-prompt contamination in a semantic cache?**
> Hard-partition Redis keys *before* similarity search using a SHA-256 scope (`build_cache_scope` hashes `prompt_version` and `system_prompt`; in multi-tenant production, include `tenant_id` and role/ACL hash). Never rely on post-filtering top-K global vectors because another tenant's entry could displace a valid match or leak private data.

**Q10. How would `RedisCacheBackend` break at 100k+ entries, and how would you redesign it?**
> Currently `list_entries()` fetches all IDs in a scope and scans vectors in Python (`O(N)` per lookup). That is sub-millisecond for ~2,000 entries with zero extra infrastructure, but at 100k+ entries Redis network serialization and linear scan blow up P95 latency. I would migrate vector search to `pgvector` HNSW, Redis Stack RediSearch HNSW, or Qdrant while keeping scope partition filters as pre-filters.

**Q11. Why did you choose TF-IDF + LogisticRegression for routing instead of calling an LLM router?**
> An LLM router adds latency (100–500ms) and token cost to every request, eating into the savings you want from routing. A linear scikit-learn model runs in <1ms locally at zero marginal cost, outputs calibrated `P(hard)` probabilities for threshold tuning, and lets you inspect exact feature weights for debugging.

**Q12. What subtle bug occurs when running `scikit-learn` `predict()` inside an `async def` FastAPI route?**
> Python's `asyncio` event loop is single-threaded. CPU-bound NumPy/scikit-learn calls block the event loop and stall all concurrent I/O requests, inflating P99 latency. At low load with tiny linear models it is sub-millisecond, but under heavy traffic you should offload CPU work via `asyncio.to_thread()` / a process pool or a dedicated inference worker.

**Q13. Why exclude `paraphrase` and `trap` rows from router `StratifiedKFold` CV?**
> Because paraphrases and minimal-edit traps share near-identical text with their `base` anchor. If an anchor lands in the training fold and its paraphrase lands in the validation fold, CV measures memorization instead of generalization (data leakage). Restricting CV to unique `base` rows ensures clean fold separation.

**Q14. How do you classify upstream LLM errors in `FallbackLLMClient`?**
> Three classes:
> 1. **Transient (`429`, `500`, `502`, `503`, `504`, timeout, network error):** Retry with exponential backoff + jitter (honoring capped `Retry-After`), then fail over to `BACKUP_MODEL`.
> 2. **Model missing (`404`):** Skip retries on the dead model and fail over immediately to `BACKUP_MODEL`.
> 3. **Deterministic client errors (`400`, `401`, `403`, content blocked):** Fail fast without retrying or spamming the backup model.

**Q15. Why use jitter with exponential backoff, and what is a retry storm?**
> Without jitter, hundreds of clients hitting a `429` or outage at `t=0` retry in lockstep at `t=0.5s`, `1s`, `2s`, re-crashing the recovering upstream (thundering herd). In microservice chains where each layer retries `N` times, load amplifies multiplicatively (`N^depth`). Jitter spreads retries across time, and capping `max_retries` + `Retry-After` limits amplification.

**Q16. Why count `thoughtsTokenCount` in Gemini cost estimation?**
> Reasoning models like Gemini 2.5 generate internal thinking tokens billed at the **output** token rate (often 3x–8x higher than input). Ignoring `thoughtsTokenCount` under-estimates real costs significantly on hard prompts where routing sends work to thinking-enabled models.

**Q17. Why report P95 latency instead of only mean latency?**
> Mean latency hides tail spikes: if 90% of requests hit cache in `5ms` and 10% wait `2,000ms` on a slow strong model with retries, the mean looks modest (`~204ms`) while 1 in 10 users suffers a 2-second hang. P95/P99 expose the experience of the slowest slice where routing, timeouts, and retries actually matter.

**Q18. Why freeze `data/test-v2.jsonl` with SHA-256 *before* running `scripts/tune.py`, and what did it catch?**
> Freezing prevents peeking at test errors and leaking them into thresholds. On length-correlated `train.jsonl`, our router scored `1.000` CV, yet on untouched frozen `test-v2.jsonl` it dropped to **`36/60` (`60.0%`)** — misrouting 9/10 wordy easy questions to `strong` and 11/12 short tricky hard questions to `cheap`. That honest test exposed spurious length correlation immediately instead of hiding behind an inflated CV score.

**Q19. How does `--resume` stay accurate for the stateful `routing_with_cache` mode?**
> Every `(mode, question_id)` result is flushed immediately to `progress.jsonl`. When resuming, `run_eval.py` replays prior successful non-`HIT` entries back into the cache in the exact original question order before evaluating remaining items, reconstructing the identical cache state as an uninterrupted run without re-spending API tokens.

**Q20. Why use exec-form `CMD ["uvicorn", ...]` in `Dockerfile` and reuse one `httpx.AsyncClient` in `lifespan`?**
> Shell-form `CMD` spawns `/bin/sh -c` as PID 1, which often fails to forward `SIGTERM` to Python, causing abrupt `SIGKILL`s that drop in-flight requests during deploys. Exec-form makes `uvicorn` PID 1 for graceful shutdown. Reusing a single `lifespan`-managed `httpx.AsyncClient` pools TCP/TLS connections (lowering latency and preventing socket/file-descriptor leaks) and closes cleanly on exit.
