"""Resumable evaluation harness comparing always_cheap, always_strong, routing, and routing_with_cache.

Supports:
  - Frozen test set verification via data/test.sha256
  - --limit N (labels run INCOMPLETE when N < total test items)
  - --resume / --run-id (flushes every item to progress.jsonl and replays cache on resume)
  - --provider gemini|mock (explicitly labels mock runs MOCK; never invents real results)
  - --rpm pacing for free-tier rate limits
  - --include-guard-ablation to also measure routing_with_cache_no_guard
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.cache.embeddings import (
    CachingEmbedder,
    Embedder,
    GeminiEmbedder,
    HashingEmbedder,
    TfidfEmbedder,
)
from app.cache.semantic_cache import MemoryCacheBackend, SemanticCache
from app.config import get_settings
from app.llm.base import LLMClient, LLMError
from app.llm.fallback import FallbackLLMClient
from app.llm.gemini import GeminiClient
from app.llm.mock import MockLLMClient
from app.pricing import PricingTable
from app.routing.classifier import DifficultyRouter
from eval.grader import grade_answer
from scripts.freeze_test_set import DEFAULT_LOCK_PATH, DEFAULT_TEST_PATH, verify_test_set

DEFAULT_MODES = ["always_cheap", "always_strong", "routing", "routing_with_cache"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def build_eval_mock_responder(test_items: list[dict[str, Any]]) -> Any:
    """Deterministic mock responder for offline harness tests & labelled MOCK demos.

    Simulates realistic capability gap: cheap model aces easy items and misses
    some hard multi-step reasoning items; strong/backup handle both accurately.
    """
    by_q = {item["question"]: item for item in test_items}

    def responder(question: str, model: str) -> str:
        item = by_q.get(question)
        if item is None:
            return f"[MOCK:{model}] Generic answer for: {question}"
        is_cheap = "cheap" in model or "lite" in model
        if is_cheap and item["difficulty"] == "hard":
            # Simulate realistic cheap-model failure on ~40% of hard items (deterministic by id).
            if sum(ord(ch) for ch in item["id"]) % 5 in (0, 1):
                return f"[MOCK:{model}] High-level summary without addressing edge cases."
        return f"[MOCK:{model}] {item['reference_answer']}"

    return responder


def _load_progress(progress_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not progress_path.exists():
        return done
    with progress_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            done[(row["mode"], row["question_id"])] = row
    return done


def _append_progress(progress_path: Path, record: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 2)


def summarize_mode(
    mode: str,
    records: list[dict[str, Any]],
    *,
    total_test_items: int,
    strong_cost_by_id: dict[str, float],
) -> dict[str, Any]:
    ok_recs = [r for r in records if not r.get("error")]
    n_eval = len(records)
    n_ok = len(ok_recs)
    n_err = n_eval - n_ok

    latencies = [float(r["latency_ms"]) for r in ok_recs]
    scores = [float(r["grade_score"]) for r in ok_recs]
    passes = [1 if r["grade_passed"] else 0 for r in ok_recs]

    easy_recs = [r for r in ok_recs if r["difficulty"] == "easy"]
    hard_recs = [r for r in ok_recs if r["difficulty"] == "hard"]

    cache_hits = [r for r in ok_recs if r["cache_status"] == "HIT"]
    para_recs = [r for r in ok_recs if r["role"] == "paraphrase"]
    para_hits = [r for r in para_recs if r["cache_status"] == "HIT"]
    trap_recs = [r for r in ok_recs if r["role"] == "trap"]
    trap_hits = [r for r in trap_recs if r["cache_status"] == "HIT"]

    # Wrong cache hit = served cached answer from a different anchor/intent OR failed rubric check.
    wrong_hits = [r for r in cache_hits if r.get("wrong_cache_hit") is True]

    total_cost = round(sum(float(r["estimated_cost_usd"]) for r in ok_recs), 6)
    cost_per_1k = round((total_cost / n_ok) * 1000.0, 4) if n_ok else 0.0

    # Compare ONLY over items evaluated in BOTH this mode and always_strong (safe on partial runs).
    paired_mode_cost = 0.0
    paired_strong_cost = 0.0
    paired_count = 0
    for r in ok_recs:
        qid = r["question_id"]
        if qid in strong_cost_by_id:
            paired_mode_cost += float(r["estimated_cost_usd"])
            paired_strong_cost += strong_cost_by_id[qid]
            paired_count += 1
    savings_pct: float | None = (
        round(((paired_strong_cost - paired_mode_cost) / paired_strong_cost) * 100.0, 2)
        if paired_count > 0 and paired_strong_cost > 0
        else None
    )

    non_hit = [r for r in ok_recs if r["cache_status"] != "HIT"]
    strong_calls = [r for r in non_hit if r["route_tier"] == "strong"]
    hard_non_hit = [r for r in non_hit if r["difficulty"] == "hard"]
    hard_routed_strong = [r for r in hard_non_hit if r["route_tier"] == "strong"]
    easy_non_hit = [r for r in non_hit if r["difficulty"] == "easy"]
    easy_routed_cheap = [r for r in easy_non_hit if r["route_tier"] == "cheap"]

    return {
        "mode": mode,
        "n_evaluated": n_eval,
        "n_total_test": total_test_items,
        "n_succeeded": n_ok,
        "n_errors": n_err,
        "quality_pass_rate": round(sum(passes) / n_ok, 4) if n_ok else 0.0,
        "quality_mean_score": round(sum(scores) / n_ok, 4) if n_ok else 0.0,
        "easy_pass_rate": round(sum(1 for r in easy_recs if r["grade_passed"]) / len(easy_recs), 4) if easy_recs else 0.0,
        "hard_pass_rate": round(sum(1 for r in hard_recs if r["grade_passed"]) / len(hard_recs), 4) if hard_recs else 0.0,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "latency_mean_ms": round(sum(latencies) / n_ok, 2) if n_ok else 0.0,
        "estimated_total_cost_usd": total_cost,
        "estimated_cost_per_1k_usd": cost_per_1k,
        "savings_vs_always_strong_pct": savings_pct,
        "savings_paired_items": paired_count,
        "cache_hits": len(cache_hits),
        "cache_hit_rate": round(len(cache_hits) / n_ok, 4) if n_ok else 0.0,
        "paraphrase_hit_rate": round(len(para_hits) / len(para_recs), 4) if para_recs else 0.0,
        "wrong_cache_hits": len(wrong_hits),
        "wrong_cache_hit_rate": round(len(wrong_hits) / len(cache_hits), 4) if cache_hits else 0.0,
        "trap_wrong_cache_hits": len(trap_hits),
        "trap_total": len(trap_recs),
        "strong_route_rate": round(len(strong_calls) / len(non_hit), 4) if non_hit else 0.0,
        "router_hard_recall": round(len(hard_routed_strong) / len(hard_non_hit), 4) if hard_non_hit else 0.0,
        "router_easy_cheap_rate": round(len(easy_routed_cheap) / len(easy_non_hit), 4) if easy_non_hit else 0.0,
        "fallback_count": sum(1 for r in ok_recs if r.get("fallback_used")),
        "total_retries": sum(int(r.get("retries", 0)) for r in records),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    status = summary["status_label"]
    banner = ""
    if "MOCK" in status:
        banner = (
            "> **MOCK RUN — NOT REAL GEMINI RESULTS**\n"
            "> This evaluation used a deterministic offline mock LLM (`provider=mock`). "
            "Do not cite these numbers as live model measurements.\n\n"
        )
    elif "INCOMPLETE" in status:
        banner = (
            "> **INCOMPLETE RUN**\n"
            f"> Evaluated {summary['items_per_mode']}/{summary['total_test_items']} frozen test questions.\n\n"
        )

    lines = [
        f"# Evaluation Report — `{summary['run_id']}` ({status})",
        "",
        banner.rstrip() if banner else "",
        f"- **Provider:** `{summary['provider']}`",
        f"- **Models:** cheap=`{summary['cheap_model']}`, strong=`{summary['strong_model']}`, backup=`{summary['backup_model']}`",
        f"- **Embedder:** `{summary['embedder']}`",
        f"- **Router threshold:** `{summary['router_threshold']}` (artifact loaded: `{summary['router_loaded']}`)",
        f"- **Cache threshold:** `{summary['cache_threshold']}`",
        f"- **Test set:** `{summary['test_path']}` ({summary['items_per_mode']}/{summary['total_test_items']} items, sha256 `{summary['test_sha256'][:16]}...`)",
        f"- **Grading method:** `{summary['grading_method']}` (deterministic rubric: required facts + forbidden polarity markers)",
        "- **Pricing note:** Estimated USD from configured per-1M-token rates (thinking tokens billed as output).",
        "",
        "| Mode | Done | Pass Rate | Mean Score | Easy Pass | Hard Pass | P95 Latency (ms) | Est. Cost / 1k ($) | Savings vs Strong (paired) | Cache Hit Rate | Wrong Cache Hits (Trap) |",
        "|------|------|-----------|------------|-----------|-----------|------------------|--------------------|----------------------------|----------------|-------------------------|",
    ]
    for m in summary["modes"]:
        sav = (
            f"{m['savings_vs_always_strong_pct']:.1f}% (n={m.get('savings_paired_items', 0)})"
            if m["savings_vs_always_strong_pct"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{m['mode']}` | {m['n_succeeded']}/{m['n_total_test']} | {m['quality_pass_rate']*100:.1f}% | {m['quality_mean_score']:.3f} | "
            f"{m['easy_pass_rate']*100:.1f}% | {m['hard_pass_rate']*100:.1f}% | "
            f"{m['latency_p95_ms']:.2f} | ${m['estimated_cost_per_1k_usd']:.4f} | "
            f"{sav} | {m['cache_hit_rate']*100:.1f}% | "
            f"{m['wrong_cache_hits']}/{m['cache_hits']} ({m['trap_wrong_cache_hits']}/{m['trap_total']}) |"
        )
    lines.append("")
    lines.append("Note: `Wrong Cache Hits` counts cache hits that served a mismatched/opposite-intent entry or failed the deterministic rubric.")
    lines.append("")
    return "\n".join(line for line in lines if line is not None)


async def run_evaluation(
    *,
    provider: str,
    run_id: str,
    test_path: Path = DEFAULT_TEST_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    results_dir: Path = Path("eval/results"),
    limit: int | None = None,
    resume: bool = False,
    rpm: float = 0.0,
    include_guard_ablation: bool = False,
    router_threshold: float | None = None,
    cache_threshold: float | None = None,
    embedder_backend: str = "gemini",
) -> dict[str, Any]:
    meta = verify_test_set(test_path, lock_path)
    all_items = load_jsonl(test_path)
    items = all_items[:limit] if limit is not None else all_items

    settings = get_settings()
    tuning_report_path = Path("models/tuning_report.json")
    tuned: dict[str, Any] = {}
    if tuning_report_path.exists():
        tuned = json.loads(tuning_report_path.read_text(encoding="utf-8"))

    eff_router_thr = (
        router_threshold
        if router_threshold is not None
        else float((tuned.get("selected_router") or {}).get("threshold", settings.router_threshold))
    )
    eff_cache_thr = (
        cache_threshold
        if cache_threshold is not None
        else float((tuned.get("selected_cache") or {}).get("threshold", settings.cache_similarity_threshold))
    )

    if provider == "mock":
        cheap_model = "mock-cheap"
        strong_model = "mock-strong"
        backup_model = "mock-backup"
        inner_llm: LLMClient = MockLLMClient(
            responder=build_eval_mock_responder(all_items),
            cheap_latency_ms=12.0,
            strong_latency_ms=48.0,
        )
    elif provider == "gemini":
        api_key = settings.get_gemini_api_key()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not found in .env. Add it to run live evaluation, or pass --provider mock for a labelled mock run."
            )
        cheap_model = settings.cheap_model
        strong_model = settings.strong_model
        backup_model = settings.backup_model
        inner_llm = GeminiClient(api_key, base_url=settings.gemini_base_url)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    fallback_llm = FallbackLLMClient(
        inner_llm,
        backup_model=backup_model,
        max_retries=settings.llm_max_retries if provider == "gemini" else 1,
        base_delay_seconds=settings.llm_retry_base_delay_seconds if provider == "gemini" else 0.0,
        max_delay_seconds=settings.llm_retry_max_delay_seconds if provider == "gemini" else 0.0,
        timeout_seconds=settings.llm_timeout_seconds,
    )

    router = DifficultyRouter.load(
        settings.router_artifact_path,
        cheap_model=cheap_model,
        strong_model=strong_model,
        threshold_override=eff_router_thr,
    )

    embedder: Embedder
    embedder_label: str
    if embedder_backend == "gemini":
        key = settings.get_gemini_api_key()
        if not key:
            raise RuntimeError("GEMINI_API_KEY required for --embedder gemini")
        raw_emb = GeminiEmbedder(
            key,
            model=settings.embedding_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=20.0,
        )
        embedder = CachingEmbedder(
            raw_emb,
            Path("models/gemini_embed_cache.json"),
            model_tag=settings.embedding_model,
        )
        embedder_label = f"gemini:{settings.embedding_model}"
    elif embedder_backend == "tfidf" and Path(settings.embedder_artifact_path).exists():
        embedder = TfidfEmbedder.load(settings.embedder_artifact_path)
        embedder_label = "tfidf"
    else:
        embedder = HashingEmbedder()
        embedder_label = "hashing"

    pricing = PricingTable(overrides=settings.get_pricing_overrides())
    modes = list(DEFAULT_MODES)
    if include_guard_ablation:
        modes.append("routing_with_cache_no_guard")

    run_dir = results_dir / run_id
    progress_path = run_dir / "progress.jsonl"
    if resume:
        # Preserve only successful entries when resuming so failed rate-limited rows get retried cleanly.
        completed = {k: v for k, v in _load_progress(progress_path).items() if not v.get("error")}
    else:
        completed = {}
    if not resume and progress_path.exists():
        progress_path.unlink()

    by_question = {it["question"]: it for it in all_items}
    min_interval = (60.0 / rpm) if rpm > 0 else 0.0
    last_call_ts = 0.0

    daily_quota_stopped = False
    daily_quota_message = ""
    short_429_retries_left = 4 if provider == "gemini" else 0

    try:
        for mode in modes:
            if daily_quota_stopped:
                break
            use_cache = mode in ("routing_with_cache", "routing_with_cache_no_guard")
            guard_on = mode != "routing_with_cache_no_guard"
            cache = SemanticCache(
                backend=MemoryCacheBackend(),
                embedder=embedder,
                similarity_threshold=eff_cache_thr,
                ttl_seconds=3600,
                max_entries=5000,
                polarity_guard=guard_on,
            )

            # On resume, replay already-completed non-HIT answers into the cache in exact order.
            if resume and use_cache:
                for item in items:
                    prev = completed.get((mode, item["id"]))
                    if prev and not prev.get("error") and prev.get("cache_status") != "HIT":
                        await cache.store(item["question"], prev["answer"], model=prev["model"])

            for idx, item in enumerate(items, start=1):
                key = (mode, item["id"])
                if key in completed and not completed[key].get("error"):
                    continue

                cache_status = "DISABLED"
                cache_sim: float | None = None
                matched_question: str | None = None
                guard_blocked = False
                answer = ""
                model_used = ""
                route_tier = "none"
                prompt_tokens = 0
                completion_tokens = 0
                thinking_tokens = 0
                latency_ms = 0.0
                cost_usd = 0.0
                fallback_used = False
                retries = 0
                error_msg: str | None = None

                if use_cache:
                    t0 = time.perf_counter()
                    lookup = await cache.lookup(item["question"])
                    cache_sim = lookup.similarity
                    guard_blocked = lookup.guard_blocked
                    if lookup.hit and lookup.answer is not None:
                        cache_status = "HIT"
                        matched_question = lookup.matched_question
                        answer = lookup.answer
                        model_used = lookup.model or "cache"
                        route_tier = "cache"
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        cost_usd = 0.0
                    else:
                        cache_status = "MISS"

                if cache_status != "HIT":
                    if mode == "always_cheap":
                        route_tier = "cheap"
                        target_model = cheap_model
                    elif mode == "always_strong":
                        route_tier = "strong"
                        target_model = strong_model
                    else:
                        dec = router.route(item["question"])
                        route_tier = dec.tier
                        target_model = dec.model

                    if min_interval > 0:
                        wait = min_interval - (time.monotonic() - last_call_ts)
                        if wait > 0:
                            await asyncio.sleep(wait)

                    while True:
                        try:
                            res = await fallback_llm.generate(
                                item["question"],
                                model=target_model,
                                max_tokens=settings.llm_max_output_tokens,
                                temperature=0.0,
                            )
                            last_call_ts = time.monotonic()
                            answer = res.answer
                            model_used = res.model
                            prompt_tokens = res.prompt_tokens
                            completion_tokens = res.completion_tokens
                            thinking_tokens = res.thinking_tokens
                            latency_ms = res.latency_ms
                            fallback_used = res.fallback_used
                            retries = res.retries
                            cost_usd = pricing.estimate_cost_usd(
                                res.model, prompt_tokens, completion_tokens, thinking_tokens
                            )
                            if use_cache:
                                await cache.store(item["question"], answer, model=model_used)
                            break
                        except LLMError as exc:
                            last_call_ts = time.monotonic()
                            if exc.error_type == "daily_quota_exhausted":
                                daily_quota_stopped = True
                                daily_quota_message = f"{mode}/{item['id']}: {exc}"
                                error_msg = str(exc)
                                retries = exc.retries_used
                                break
                            if exc.error_type == "rate_limited" and short_429_retries_left > 0:
                                short_429_retries_left -= 1
                                pause = min(65.0, max(15.0, exc.retry_after_seconds or 20.0))
                                print(
                                    f"[RATE LIMIT] Short 429 on {mode}/{item['id']}; sleeping {pause:.0f}s then resuming...",
                                    flush=True,
                                )
                                await asyncio.sleep(pause)
                                continue
                            error_msg = str(exc)
                            retries = exc.retries_used
                            break

                if daily_quota_stopped:
                    print(f"[DAILY QUOTA STOPPED] {daily_quota_message}", flush=True)
                    break

                grade = grade_answer(answer, item["grading"]) if not error_msg else None
                wrong_cache_hit = False
                if cache_status == "HIT" and not error_msg:
                    matched_item = by_question.get(matched_question or "")
                    if item["role"] == "trap":
                        wrong_cache_hit = True
                    elif matched_item is not None and (
                        matched_item["id"] != item["id"]
                        and matched_item["id"] != item.get("anchor_id")
                        and matched_item.get("anchor_id") != item["id"]
                    ):
                        wrong_cache_hit = True
                    elif grade is not None and not grade.passed:
                        wrong_cache_hit = True

                rec = {
                    "mode": mode,
                    "question_id": item["id"],
                    "difficulty": item["difficulty"],
                    "role": item["role"],
                    "cache_status": cache_status,
                    "cache_similarity": cache_sim,
                    "cache_guard_blocked": guard_blocked,
                    "matched_question": matched_question,
                    "wrong_cache_hit": wrong_cache_hit,
                    "route_tier": route_tier,
                    "model": model_used,
                    "answer": answer,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "thinking_tokens": thinking_tokens,
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": cost_usd,
                    "fallback_used": fallback_used,
                    "retries": retries,
                    "grade_passed": grade.passed if grade else False,
                    "grade_score": grade.score if grade else 0.0,
                    "grade_missing": grade.missing if grade else [],
                    "grade_forbidden": grade.forbidden_hits if grade else [],
                    "error": error_msg,
                }
                _append_progress(progress_path, rec)
                completed[key] = rec
                if provider == "gemini":
                    print(
                        f"[{mode}] {idx}/{len(items)} {item['id']} cache={cache_status} "
                        f"model={model_used} pass={rec['grade_passed']} lat={latency_ms:.0f}ms "
                        f"tok={prompt_tokens}+{completion_tokens}+{thinking_tokens}t"
                        + (" ERR=" + (error_msg or "")[:60] if error_msg else ""),
                        flush=True,
                    )
    finally:
        await fallback_llm.aclose()
        aclose = getattr(embedder, "aclose", None)
        if aclose is not None:
            await aclose()

    missing_or_error = any(
        (m, it["id"]) not in completed or completed[(m, it["id"])].get("error")
        for m in modes
        for it in items
    )
    is_incomplete = len(items) < len(all_items) or missing_or_error or daily_quota_stopped
    if provider == "mock":
        status_label = "MOCK_INCOMPLETE" if is_incomplete else "MOCK"
    else:
        status_label = "INCOMPLETE" if is_incomplete else "COMPLETE"

    strong_cost_by_id = {
        it["id"]: float(completed[("always_strong", it["id"])]["estimated_cost_usd"])
        for it in items
        if ("always_strong", it["id"]) in completed
        and not completed[("always_strong", it["id"])].get("error")
    }

    mode_summaries = [
        summarize_mode(
            mode,
            [completed[(mode, it["id"])] for it in items if (mode, it["id"]) in completed],
            total_test_items=len(all_items),
            strong_cost_by_id=strong_cost_by_id,
        )
        for mode in modes
    ]

    summary = {
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "status_label": status_label,
        "daily_quota_stopped": daily_quota_stopped,
        "daily_quota_message": daily_quota_message,
        "provider": provider,
        "cheap_model": cheap_model,
        "strong_model": strong_model,
        "backup_model": backup_model,
        "embedder": embedder_label,
        "router_loaded": router.is_loaded,
        "router_threshold": eff_router_thr,
        "cache_threshold": eff_cache_thr,
        "test_path": str(test_path.as_posix()),
        "test_sha256": meta["sha256"],
        "items_per_mode": len(items),
        "total_test_items": len(all_items),
        "grading_method": "deterministic_rubric_v1",
        "modes": mode_summaries,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable LLM Gateway evaluation.")
    parser.add_argument("--provider", choices=["gemini", "mock"], required=True)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rpm", type=float, default=0.0, help="Rate-limit pacing in requests per minute.")
    parser.add_argument("--include-guard-ablation", action="store_true")
    parser.add_argument("--router-threshold", type=float, default=None)
    parser.add_argument("--cache-threshold", type=float, default=None)
    parser.add_argument("--embedder", choices=["gemini", "hashing", "tfidf"], default="gemini")
    args = parser.parse_args()

    try:
        summary = asyncio.run(
            run_evaluation(
                provider=args.provider,
                run_id=args.run_id,
                test_path=args.test_path,
                lock_path=args.lock_path,
                results_dir=args.results_dir,
                limit=args.limit,
                resume=args.resume,
                rpm=args.rpm,
                include_guard_ablation=args.include_guard_ablation,
                router_threshold=args.router_threshold,
                cache_threshold=args.cache_threshold,
                embedder_backend=args.embedder,
            )
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    report_path = args.results_dir / args.run_id / "report.md"
    print(report_path.read_text(encoding="utf-8"))
    print(f"Artifacts saved in: {args.results_dir / args.run_id}")
    if summary["status_label"].endswith("INCOMPLETE"):
        print("NOTE: Run marked INCOMPLETE.")


if __name__ == "__main__":
    main()
