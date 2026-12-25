# Evaluation Report — `mock_full_v1` (MOCK)

> **MOCK RUN — NOT REAL GEMINI RESULTS**
> This evaluation used a deterministic offline mock LLM (`provider=mock`). Do not cite these numbers as live model measurements.
- **Provider:** `mock`
- **Models:** cheap=`mock-cheap`, strong=`mock-strong`, backup=`mock-backup`
- **Embedder:** `tfidf`
- **Router threshold:** `0.5` (artifact loaded: `True`)
- **Cache threshold:** `0.7`
- **Test set:** `data/test.jsonl` (72/72 items, sha256 `c7aec0d1d723531e...`)
- **Grading method:** `deterministic_rubric_v1` (deterministic rubric: required facts + forbidden polarity markers)
- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).

| Mode | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong | Cache Hit Rate | Wrong Cache Hits (Trap) |
|------|-----------|------------|-----------|-----------|------------------|--------------------|-------------------|----------------|-------------------------|
| `always_cheap` | 86.1% | 0.861 | 100.0% | 58.3% | 34.12 | $0.0109 | 86.2% | 0.0% | 0/0 (0/12) |
| `always_strong` | 98.6% | 0.995 | 100.0% | 95.8% | 73.31 | $0.0794 | 0.0% | 0.0% | 0/0 (0/12) |
| `routing` | 98.6% | 0.995 | 100.0% | 95.8% | 66.23 | $0.0536 | 32.5% | 0.0% | 0/0 (0/12) |
| `routing_with_cache` | 86.1% | 0.875 | 83.3% | 91.7% | 64.53 | $0.0503 | 36.7% | 19.4% | 9/14 (1/12) |
| `routing_with_cache_no_guard` | 72.2% | 0.736 | 62.5% | 91.7% | 60.81 | $0.0491 | 38.2% | 33.3% | 19/24 (11/12) |

Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.
