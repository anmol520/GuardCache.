# Evaluation Report — `mock_full_v2` (MOCK)

> **MOCK RUN — NOT REAL GEMINI RESULTS**
> This evaluation used a deterministic offline mock LLM (`provider=mock`). Do not cite these numbers as live model measurements.
- **Provider:** `mock`
- **Models:** cheap=`mock-cheap`, strong=`mock-strong`, backup=`mock-backup`
- **Embedder:** `hashing`
- **Router threshold:** `0.5` (artifact loaded: `True`)
- **Cache threshold:** `0.7`
- **Test set:** `data/test.jsonl` (72/72 items, sha256 `c7aec0d1d723531e...`)
- **Grading method:** `deterministic_rubric_v1` (deterministic rubric: required facts + forbidden polarity markers)
- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).

| Mode | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong | Cache Hit Rate | Wrong Cache Hits (Trap) |
|------|-----------|------------|-----------|-----------|------------------|--------------------|-------------------|----------------|-------------------------|
| `always_cheap` | 86.1% | 0.861 | 100.0% | 58.3% | 33.72 | $0.0109 | 86.2% | 0.0% | 0/0 (0/12) |
| `always_strong` | 98.6% | 0.995 | 100.0% | 95.8% | 70.12 | $0.0794 | 0.0% | 0.0% | 0/0 (0/12) |
| `routing` | 98.6% | 0.995 | 100.0% | 95.8% | 63.91 | $0.0536 | 32.5% | 0.0% | 0/0 (0/12) |
| `routing_with_cache` | 98.6% | 0.995 | 100.0% | 95.8% | 65.28 | $0.0528 | 33.5% | 9.7% | 0/7 (0/12) |
| `routing_with_cache_no_guard` | 86.1% | 0.870 | 81.2% | 95.8% | 60.14 | $0.0517 | 34.9% | 22.2% | 9/16 (9/12) |

Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.
