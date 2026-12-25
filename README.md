# LLM Gateway

A FastAPI gateway that makes LLM calls **cheaper and more reliable**, using difficulty routing, semantic caching with a polarity guard (`gemini-embedding-001`), retry/backoff/backup fallback, Postgres request logging, Redis caching and rate limiting, API key auth, and a frozen evaluation harness — verified end to end with **real Docker Compose (Postgres 16 + Redis 7)** and **real Gemini 3 API calls**.

> [!WARNING]
> **Status — Evaluation Incomplete & Router Underperforms**
> - **Evaluation is incomplete:** Live evaluation (`gem_v2_full_v1` on frozen `data/test-v2.jsonl`) stopped on `gemini-3-flash-preview`'s free-tier daily request quota with `always_cheap` at **`60/60`**, `always_strong` at **`36/60`**, and `routing`, `routing_with_cache`, and `routing_with_cache_no_guard` at **`0/60`**.
> - **Router underperforms on harder prompts:** Although the `scikit-learn` router scored `1.000` CV on length-correlated `data/train.jsonl`, it dropped to **`36/60` (`60.0%`)** on harder, length-decorrelated `data/test-v2.jsonl` (`28/40` easy→cheap, `8/20` hard→strong), exposing shortcut learning on prompt length and keywords.

---

## Architecture

```mermaid
flowchart LR
    Client["Client (X-API-Key)"] --> Auth["Auth (SHA-256 + compare_digest)"]
    Auth --> RL["Rate Limiter (Redis Lua)"]
    RL -->|"429 + Retry-After"| Client
    RL --> CacheLookup{"Semantic Cache\n(gemini-embedding-001\n+ Polarity Guard)"}
    CacheLookup -->|"HIT (0 LLM tokens)"| LogDB["Postgres 16 RequestLog"]
    CacheLookup -->|"MISS / BYPASS"| Router["Difficulty Router\n(scikit-learn LogReg)"]
    Router -->|"p_hard < 0.50"| Cheap["CHEAP_MODEL\n(gemini-3.1-flash-lite)"]
    Router -->|"p_hard >= 0.50"| Strong["STRONG_MODEL\n(gemini-3-flash-preview)"]
    Cheap --> Fallback["FallbackLLMClient\n(Timeout + Backoff + Jitter\n+ Retry-After)"]
    Strong --> Fallback
    Fallback -->|"Exhausted / 404"| Backup["BACKUP_MODEL\n(gemini-3.5-flash-lite)"]
    Fallback --> CacheStore["Redis 7 Vector Cache\n(TTL + scope hash)"]
    Backup --> CacheStore
    CacheStore --> LogDB
    LogDB --> Stats["GET /stats\n(P50/P95/P99, paired savings)"]
    LogDB --> Client
```

See [DECISIONS.md](DECISIONS.md) for all 17 ADRs and [LEARN.md](LEARN.md) for the file-by-file walkthrough and 20 interview Q&As.

---

## Setup & Usage

### 1. Local Environment (Python 3.13 + `uv`)

```powershell
cd C:\Users\HP\.gemini\antigravity\scratch\llm-gateway
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and change `GATEWAY_API_KEYS` in `.env` (gitignored; key is sent via `x-goog-api-key` header and never printed or committed).

### 2. Verify Accessible Models

```powershell
.venv\Scripts\python.exe -m scripts.check_models
```

> **Model note (Dec 2026):** `GET /v1beta/models` still lists `gemini-2.5-*`, but `generateContent` returns HTTP `404` (*"no longer available to new users"*). Live-verified models configured here: `gemini-3.1-flash-lite` (cheap), `gemini-3-flash-preview` (strong), `gemini-3.5-flash-lite` (backup), and `gemini-embedding-001` (embeddings).

### 3. Run With Docker Compose (Verified Live)

```powershell
docker compose up --build -d
```

- `llm-gateway-api-1` — `http://127.0.0.1:8000` (`/health`, `/ask`, `/stats`, `/docs`)
- `llm-gateway-postgres-1` — host port `5433` → container `5432` (avoids colliding with local Postgres on `5432`)
- `llm-gateway-redis-1` — port `6379`

### 4. Tests & Linting

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check --select F,B,UP,S,I app eval scripts tests
```

---

## Real Measured Results

> **No mock numbers are presented below.** Mocked tests run strictly inside `pytest`. All evaluation numbers below come from live Gemini 3 API calls, live `gemini-embedding-001` vectors, live Docker Compose containers, or deterministic local checks on frozen datasets.

### 1. Live Docker Compose + Postgres 16 + Redis 7 Verification

`GET /health` returned: `{"status":"ok","provider":"gemini","database":"ok","cache":"ok","rate_limiter":"ok","router_loaded":true}`.

Three sequential `POST /ask` calls against `http://127.0.0.1:8000/ask`:

| Call | Question | Model / Tier | Cache | Similarity | Guard Blocked | Tokens | Latency | Est. Cost |
|------|----------|--------------|-------|------------|---------------|--------|---------|-----------|
| 1 | Enable automated backups on AWS RDS Postgres via CLI | `gemini-3.1-flash-lite` (`cheap`, `p_hard=0.0542`) | `MISS` | — | `false` | `571` | `9,823ms` | `$0.0008365` |
| 2 | Paraphrase: *"What AWS CLI flags turn on automatic RDS Postgres backup retention?"* | `gemini-3.1-flash-lite` (`cache`) | **`HIT`** | **`0.9021`** | `false` | **`0`** | **`530ms`** | **`$0.0000`** |
| 3 | Trap: *"How do I **disable** automated backups on AWS RDS Postgres via CLI?"* | `gemini-3.1-flash-lite` (`cheap`) | **`MISS`** | **`0.9420`** | **`true`** (`enable_vs_disable`) | `397` | `2,941ms` | `$0.0005755` |

Verified directly inside `llm-gateway-postgres-1` (`psql`: 3 rows logged with `api_key_hash=dcf59bdf0348`, zero raw keys, `cache_guard_blocked=t` on call 3) and `llm-gateway-redis-1` (`redis-cli`: `llmgw:semcache:item:*`, `llmgw:semcache:index:*`, and `llmgw:rl:dcf59bdf0348`). `GET /stats` reported `33.3%` cache hit rate and `64.55%` estimated savings vs the `gemini-3-flash-preview` baseline.

### 2. Tuning Strictly on `data/train.jsonl` (`gemini-embedding-001`)

Both frozen test sets (`data/test.sha256` and `data/test-v2.sha256`) were verified untouched and never read by `scripts/tune.py` (`models/tuning_report.json`):
- **Router 5-fold CV** (54 unique `base` rows): `C=0.5`, `threshold=0.5`, CV accuracy `1.000` (see shortcut-learning failure on `test-v2` below!).
- **Cache sweep (`gemini-embedding-001`)** across 9 paraphrases, 9 traps, and 1,431 unrelated base pairs:

| Threshold | Guard | Paraphrase Hits | Trap Wrong Hits | Unrelated Collisions |
|-----------|-------|-----------------|-----------------|----------------------|
| `0.85` | OFF | 9/9 (100%) | **6/9 (66.7%)** | 0/1431 |
| `0.90` | OFF | 9/9 (100%) | **2/9 (22.2%)** | 0/1431 |
| **`0.90` (selected)** | **ON** | **9/9 (100%)** | **0/9 (0.0%)** | **0/1431** |
| `0.94` | OFF | 4/9 (44.4%) | **1/9 (11.1%)** | 0/1431 |
| `0.96` | OFF | 3/9 (33.3%) | **1/9 (11.1%)** | 0/1431 |

Even on dense `gemini-embedding-001` vectors, raising the threshold to **`0.96`** failed to eliminate all traps while destroying two-thirds of paraphrase recall.

### 3. Live Evaluation on Frozen `data/test-v2.jsonl` (`60` items, `sha256=38820394ecdbe720...`)

**Smoke run (`eval/results/gem_v2_smoke_v2/report.md`, `INCOMPLETE` `--limit 8`, `max_tokens=1024`, 0 errors):**

| Mode | Done | Raw Rubric Pass | P95 Latency | Est. Cost / 1k ($) | Savings vs Strong |
|------|------|-----------------|-------------|--------------------|-------------------|
| `always_cheap` (`gemini-3.1-flash-lite`) | 8/60 | 87.5% (7/8) | `6,793ms` | `$0.9443` | `68.6%` |
| `always_strong` (`gemini-3-flash-preview`) | 8/60 | 75.0% (6/8) | `6,211ms` | `$3.0097` | `0.0%` |
| `routing` | 8/60 | 87.5% (7/8) | `4,373ms` | `$0.9443` | `68.6%` |
| `routing_with_cache` | 8/60 | 87.5% (7/8) | `3,426ms` | `$0.9443` | `68.6%` |

**Full run (`eval/results/gem_v2_full_v1/report.md`, `INCOMPLETE` — stopped cleanly on `gemini-3-flash-preview` free-tier daily quota at `always_strong/v2_h17`, `max_tokens=1536`):**

| Mode | Done | Raw Rubric Pass | Human-Audited Pass | Mean Thinking Tok | P95 Latency | Est. Cost / 1k ($) | Paired Savings vs Strong |
|------|------|-----------------|--------------------|-------------------|-------------|--------------------|--------------------------|
| `always_cheap` (`gemini-3.1-flash-lite`) | **60/60** | 88.3% (53/60) | **100.0% (60/60)** | **0** | `11,396ms`* | **`$0.8237`** | **`72.2%` (n=36)** |
| `always_strong` (`gemini-3-flash-preview`) | **36/60** | 88.9% (32/36) | **94.4% (34/36)**† | **411.3** (`0–807`) | `9,522ms` | `$2.8290` | `0.0%` (n=36) |
| `routing` | 0/60 | — | — | — | — | — | Stopped (daily quota) |
| `routing_with_cache` | 0/60 | — | — | — | — | — | Stopped (daily quota) |
| `routing_with_cache_no_guard` | 0/60 | — | — | — | — | — | Stopped (daily quota) |

*\*`always_cheap` P95 includes 2 transient retry spikes (`v2_h20` at `38.7s`, `v2_p10` at `37.8s`, both `retries=1`). `always_strong/v2_e08` triggered a **real live fallback** to `gemini-3.5-flash-lite` (`retries=2`, `fallback_used=True`, `4.3s`, `pass=True`).*
*†`always_strong/v2_h15` (`725+807t=1532`) and `v2_h16` (`844+688t=1532`) **truncated mid-answer** at the combined `maxOutputTokens=1536` ceiling because Gemini 3 counts thinking + visible tokens against the same budget! (The other 2 `always_strong` failures, `v2_e03` and `v2_e06`, were rubric false negatives.)*

### 4. Standalone Audits on Frozen `data/test-v2.jsonl` (No `generateContent` Quota Used)

**A. Router generalization (0 API calls) — real shortcut-learning failure exposed:**
- `Easy → cheap`: **`28/40` (`70.0%`)** — **9/10 wordy polite easy questions** (`v2_e09`..`v2_e18`) were misrouted to `strong` (`p_hard=0.66–0.95`).
- `Hard → strong`: **`8/20` (`40.0%`)** — **11/12 short tricky hard questions** (`v2_h01`, `v2_h03`–`v2_h12`, `v2_h14`) were misrouted to `cheap` (`p_hard=0.02–0.48`).
- **Overall: `36/60` (`60.0%`)** vs `1.000` CV on `train.jsonl` — length-correlated training data caused severe shortcut learning!

**B. `gemini-embedding-001` semantic cache + guard (`thr=0.90`, separate embedding quota, 60 vectors):**

| Guard | Paraphrase Hits | Trap Wrong Hits | Unrelated Collisions |
|-------|-----------------|-----------------|----------------------|
| OFF | 6/10 (60%) | **5/10 (50%)** | 0/780 |
| **ON** | **6/10 (60%)** | **2/10 (20%)** | **0/780** |

- Guard **blocked** `v2_t01` (`enable`/`disable`, `sim=0.9420`), `v2_t02` (`allow`/`block`, `sim=0.9539`), `v2_t05` (`grant`/`revoke`, `sim=0.9379`), plus 5 lower-similarity traps (`v2_t03/04/06/07/09`).
- **2 traps slipped past the rule-based guard:**
  1. `v2_t08`: **`RBAC` vs `ABAC`** (`sim=0.9237`) — unlisted acronym swap inside identical polite framing.
  2. `v2_t10`: **`SMTPS` (implicit TLS) vs `SMTP` (STARTTLS)** (`sim=0.9451`) — protocol mode distinction without numeric literals or listed antonym pairs.
- 4 paraphrases scored `0.8405–0.8887` (just under the `0.90` threshold tuned on `train.jsonl`).

### 5. Grading & Truncation Audit of All 11 Rubric Failures (`gem_v2_full_v1`)

Every rubric failure was read in full — **9 were grading false negatives and 2 were real `maxOutputTokens` truncations**:
- **2 real truncations (`always_strong`):** `v2_h15` (`725` visible + `807` thinking = `1532`) and `v2_h16` (`844` visible + `688` thinking = `1532`) hit the combined `maxOutputTokens=1536` cap and were cut off mid-answer.
- **9 grading false negatives (model answers were correct):**
  - `always_cheap/v2_e03`, `v2_p03`, `always_strong/v2_e03`: correct HTTP 301 answer; tripped `forbidden: ["302"]` by adding a *"301 vs. 302"* comparison table.
  - `always_cheap/v2_t03`: correct HTTP 302 answer; tripped `forbidden: ["301", "moved permanently"]` via a *"302 vs. 301"* table.
  - `always_cheap/v2_t10`: correct Port 465 answer; tripped `forbidden: ["587"]` by contrasting Port 465 vs Port 587.
  - `always_cheap/v2_p01`: correct RDS enable answer; tripped `forbidden: ["retention-period 0", "disable automated"]` via a bonus *"Disabling Backups"* note.
  - `always_cheap/v2_p07`: correct K8s etcd encryption guide; tripped `forbidden: ["decrypt"]` while explaining key rotation.
  - `always_strong/v2_e06`: correct Postgres slow-query guide; tripped `forbidden: ["= -1"]` by showing the commented default `#log_min_duration_statement = -1`.
  - `always_cheap/v2_h20`: correct skewed-dataset explanation (*"predicts 'Easy' for every single request... Base Rate Fallacy"*); missed literal `"always-cheap"` / `"0%"` keywords.

---

## Limitations & What Could Not Be Completed

- **`gem_v2_full_v1` stopped at daily quota:** `gemini-3-flash-preview` hit its free-tier daily request cap again at `always_strong/v2_h17` (36/60 saved in `always_strong`, 60/60 in `always_cheap`, leaving `routing`, `routing_with_cache`, and `routing_with_cache_no_guard` at `0/60`). Resume after quota resets (or with billing enabled) using:
  ```powershell
  .venv\Scripts\python.exe -m eval.run_eval --provider gemini --test-path data/test-v2.jsonl --lock-path data/test-v2.sha256 --run-id gem_v2_full_v1 --resume --rpm 15 --include-guard-ablation --embedder gemini
  ```
- **Router generalization:** Needs a length-decorrelated training set (short hard questions + wordy easy questions) and/or a stronger semantic/complexity classifier before routing can be trusted on arbitrary user prompts.
- **No quality gap observed on `test-v2`:** `gemini-3.1-flash-lite` achieved 100% human-audited accuracy across all 60 items with 0 thinking tokens; harder tasks (e.g., multi-file code debugging or competition math) are needed to justify paying ~3x more for `gemini-3-flash-preview`.
- **Rule-based polarity guard blind spots:** Caught action/negation/numeric flips, but missed `RBAC`/`ABAC` and `SMTPS`/`STARTTLS`. Upgrading to an NLI cross-encoder or entity-token check would close this gap.
- **Keyword rubric grading false negatives:** Helpful comparative explanations trip `forbidden` terms (`302`, `587`, `= -1`). Always audit failures manually or pair with a blind LLM-as-judge check.
- **Redis linear scan & fixed-window bursts:** `RedisCacheBackend` scans up to `CACHE_MAX_ENTRIES` (2,000) in Python; fixed-window rate limiting allows up to 2x boundary bursts.
- **Pricing estimates only:** Rates in `app/pricing.py` are paid-tier estimates per 1M tokens (thinking tokens billed as output), not live invoices.
