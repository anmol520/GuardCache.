# Evaluation Report — `gem_v2_full_v1` (INCOMPLETE)

> **INCOMPLETE RUN**
> Evaluated 60/60 frozen test questions.
- **Provider:** `gemini`
- **Models:** cheap=`gemini-3.1-flash-lite`, strong=`gemini-3-flash-preview`, backup=`gemini-3.5-flash-lite`
- **Embedder:** `gemini:gemini-embedding-001`
- **Router threshold:** `0.5` (artifact loaded: `True`)
- **Cache threshold:** `0.9`
- **Test set:** `data/test-v2.jsonl` (60/60 items, sha256 `38820394ecdbe720...`)
- **Grading method:** `deterministic_rubric_v1` (deterministic rubric: required facts + forbidden polarity markers)
- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).

| Mode | Done | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong (paired) | Cache Hit Rate | Wrong Cache Hits (Trap) |
|------|------|-----------|------------|-----------|-----------|------------------|--------------------|----------------------------|----------------|-------------------------|
| `always_cheap` | 60/60 | 88.3% | 0.894 | 85.0% | 95.0% | 11396.08 | $0.8237 | 72.2% (n=36) | 0.0% | 0/0 (0/10) |
| `always_strong` | 36/60 | 88.9% | 0.926 | 90.0% | 87.5% | 9522.04 | $2.8290 | 0.0% (n=36) | 0.0% | 0/0 (0/0) |
| `routing` | 0/60 | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | N/A | 0.0% | 0/0 (0/0) |
| `routing_with_cache` | 0/60 | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | N/A | 0.0% | 0/0 (0/0) |
| `routing_with_cache_no_guard` | 0/60 | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | N/A | 0.0% | 0/0 (0/0) |

Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.
