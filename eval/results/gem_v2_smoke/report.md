# Evaluation Report — `gem_v2_smoke` (INCOMPLETE)

> **INCOMPLETE RUN**
> Evaluated 4/60 frozen test questions.
- **Provider:** `gemini`
- **Models:** cheap=`gemini-2.5-flash-lite`, strong=`gemini-2.5-flash`, backup=`gemini-2.5-pro`
- **Embedder:** `gemini:gemini-embedding-001`
- **Router threshold:** `0.5` (artifact loaded: `True`)
- **Cache threshold:** `0.9`
- **Test set:** `data/test-v2.jsonl` (4/60 items, sha256 `38820394ecdbe720...`)
- **Grading method:** `deterministic_rubric_v1` (deterministic rubric: required facts + forbidden polarity markers)
- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).

| Mode | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong | Cache Hit Rate | Wrong Cache Hits (Trap) |
|------|-----------|------------|-----------|-----------|------------------|--------------------|-------------------|----------------|-------------------------|
| `always_cheap` | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | 0.0% | 0.0% | 0/0 (0/0) |
| `always_strong` | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | 0.0% | 0.0% | 0/0 (0/0) |
| `routing` | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | 0.0% | 0.0% | 0/0 (0/0) |
| `routing_with_cache` | 0.0% | 0.000 | 0.0% | 0.0% | 0.00 | $0.0000 | 0.0% | 0.0% | 0/0 (0/0) |

Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.
