# Evaluation Report — `gem_v2_smoke_v2` (INCOMPLETE)

> **INCOMPLETE RUN**
> Evaluated 8/60 frozen test questions.
- **Provider:** `gemini`
- **Models:** cheap=`gemini-3.1-flash-lite`, strong=`gemini-3-flash-preview`, backup=`gemini-3.5-flash-lite`
- **Embedder:** `gemini:gemini-embedding-001`
- **Router threshold:** `0.5` (artifact loaded: `True`)
- **Cache threshold:** `0.9`
- **Test set:** `data/test-v2.jsonl` (8/60 items, sha256 `38820394ecdbe720...`)
- **Grading method:** `deterministic_rubric_v1` (deterministic rubric: required facts + forbidden polarity markers)
- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).

| Mode | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong | Cache Hit Rate | Wrong Cache Hits (Trap) |
|------|-----------|------------|-----------|-----------|------------------|--------------------|-------------------|----------------|-------------------------|
| `always_cheap` | 87.5% | 0.875 | 87.5% | 0.0% | 6793.17 | $0.9443 | 68.6% | 0.0% | 0/0 (0/0) |
| `always_strong` | 75.0% | 0.750 | 75.0% | 0.0% | 6211.33 | $3.0097 | 0.0% | 0.0% | 0/0 (0/0) |
| `routing` | 87.5% | 0.875 | 87.5% | 0.0% | 4373.34 | $0.9443 | 68.6% | 0.0% | 0/0 (0/0) |
| `routing_with_cache` | 87.5% | 0.875 | 87.5% | 0.0% | 3426.25 | $0.9443 | 68.6% | 0.0% | 0/0 (0/0) |

Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.
