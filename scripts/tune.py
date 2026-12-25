"""Train router and tune routing/cache thresholds STRICTLY on data/train.jsonl.

Never reads data/test.jsonl! Verifies data/test.sha256 before starting if present.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from app.cache.embeddings import (
    CachingEmbedder,
    Embedder,
    GeminiEmbedder,
    HashingEmbedder,
    TfidfEmbedder,
    cosine_similarity,
)
from app.cache.guard import check_cache_safety
from app.config import get_settings
from app.routing.classifier import DifficultyRouter, build_router_pipeline
from scripts.freeze_test_set import DEFAULT_LOCK_PATH, DEFAULT_TEST_PATH, verify_test_set

TRAIN_PATH = Path("data/train.jsonl")
ROUTER_OUT = Path("models/router.joblib")
EMBEDDER_OUT = Path("models/embedder.joblib")
EMBED_CACHE_OUT = Path("models/gemini_embed_cache.json")
REPORT_OUT = Path("models/tuning_report.json")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


async def sweep_cache_thresholds(
    train_rows: list[dict[str, Any]],
    embedder: Embedder,
    thresholds: list[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure paraphrase hit rate, trap wrong hits, AND unrelated base collisions on train."""
    by_id = {r["id"]: r for r in train_rows}
    base_rows = [r for r in train_rows if r.get("role") == "base"]
    paraphrases = [
        r for r in train_rows if r.get("role") == "paraphrase" and r.get("anchor_id") in by_id
    ]
    traps = [r for r in train_rows if r.get("role") == "trap" and r.get("anchor_id") in by_id]

    vecs: dict[str, list[float]] = {}
    for row in train_rows:
        vecs[row["id"]] = await embedder.embed(row["question"])

    def eval_config(polarity_guard: bool) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for thr in thresholds:
            para_hits = 0
            for p in paraphrases:
                sim = cosine_similarity(vecs[p["id"]], vecs[p["anchor_id"]])
                guard_ok = (
                    check_cache_safety(p["question"], by_id[p["anchor_id"]]["question"]).allowed
                    if polarity_guard
                    else True
                )
                if sim >= thr and guard_ok:
                    para_hits += 1

            trap_wrong_hits = 0
            for t in traps:
                sim = cosine_similarity(vecs[t["id"]], vecs[t["anchor_id"]])
                guard_ok = (
                    check_cache_safety(t["question"], by_id[t["anchor_id"]]["question"]).allowed
                    if polarity_guard
                    else True
                )
                if sim >= thr and guard_ok:
                    trap_wrong_hits += 1

            # Check unrelated base-to-base collisions (catches OOV boilerplate collapse!)
            unrelated_hits = 0
            unrelated_total = 0
            for i in range(len(base_rows)):
                for j in range(i + 1, len(base_rows)):
                    a, b = base_rows[i], base_rows[j]
                    unrelated_total += 1
                    sim = cosine_similarity(vecs[a["id"]], vecs[b["id"]])
                    guard_ok = (
                        check_cache_safety(b["question"], a["question"]).allowed
                        if polarity_guard
                        else True
                    )
                    if sim >= thr and guard_ok:
                        unrelated_hits += 1

            results.append(
                {
                    "threshold": round(thr, 2),
                    "polarity_guard": polarity_guard,
                    "paraphrase_hits": para_hits,
                    "paraphrase_total": len(paraphrases),
                    "paraphrase_hit_rate": (
                        round(para_hits / len(paraphrases), 4) if paraphrases else 0.0
                    ),
                    "trap_wrong_hits": trap_wrong_hits,
                    "trap_total": len(traps),
                    "trap_wrong_hit_rate": round(trap_wrong_hits / len(traps), 4) if traps else 0.0,
                    "unrelated_collisions": unrelated_hits,
                    "unrelated_pairs_total": unrelated_total,
                }
            )
        return results

    return eval_config(False), eval_config(True)


def tune(*, embedder_backend: str = "hashing", embedding_rpm: float = 60.0) -> dict[str, Any]:
    if DEFAULT_LOCK_PATH.exists():
        verify_test_set(DEFAULT_TEST_PATH, DEFAULT_LOCK_PATH)
        print("Verified frozen test.jsonl hash before tuning (test sets NOT read).")
    v2_lock = Path("data/test-v2.sha256")
    if v2_lock.exists():
        verify_test_set(Path("data/test-v2.jsonl"), v2_lock)
        print("Verified frozen test-v2.jsonl hash before tuning (test sets NOT read).")

    settings = get_settings()
    train_rows = load_jsonl(TRAIN_PATH)

    # Use ONLY unique base questions for router CV so paraphrase/trap pairs cannot leak across folds.
    base_rows = [r for r in train_rows if r.get("role") == "base"]
    questions = [r["question"] for r in base_rows]
    labels = np.array([1 if r["difficulty"] == "hard" else 0 for r in base_rows], dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    c_candidates = [0.5, 1.0, 2.0, 4.0]
    thr_candidates = [round(x, 2) for x in np.arange(0.30, 0.71, 0.05)]

    best_router: dict[str, Any] | None = None
    router_sweep: list[dict[str, Any]] = []

    for c_val in c_candidates:
        oof_probs = np.zeros(len(base_rows), dtype=np.float64)
        for train_idx, val_idx in skf.split(questions, labels):
            pipe = build_router_pipeline(c_value=c_val)
            x_tr = [questions[i] for i in train_idx]
            y_tr = labels[train_idx]
            x_va = [questions[i] for i in val_idx]
            pipe.fit(x_tr, y_tr)
            oof_probs[val_idx] = pipe.predict_proba(x_va)[:, 1]

        for thr in thr_candidates:
            preds = (oof_probs >= thr).astype(int)
            tp = int(np.sum((preds == 1) & (labels == 1)))
            fp = int(np.sum((preds == 1) & (labels == 0)))
            tn = int(np.sum((preds == 0) & (labels == 0)))
            fn = int(np.sum((preds == 0) & (labels == 1)))
            hard_recall = tp / max(1, tp + fn)
            easy_cheap_rate = tn / max(1, tn + fp)
            strong_rate = (tp + fp) / len(labels)
            acc = (tp + tn) / len(labels)
            f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
            # Utility: favor high hard recall while saving strong-model calls.
            utility = round(0.60 * hard_recall + 0.40 * easy_cheap_rate, 4)
            entry = {
                "c_value": c_val,
                "threshold": thr,
                "cv_accuracy": round(acc, 4),
                "cv_f1": round(f1, 4),
                "hard_recall": round(hard_recall, 4),
                "easy_cheap_rate": round(easy_cheap_rate, 4),
                "strong_route_rate": round(strong_rate, 4),
                "utility": utility,
            }
            router_sweep.append(entry)
            if best_router is None or (
                entry["utility"],
                entry["hard_recall"],
                -abs(entry["threshold"] - 0.50),
                -entry["strong_route_rate"],
            ) > (
                best_router["utility"],
                best_router["hard_recall"],
                -abs(best_router["threshold"] - 0.50),
                -best_router["strong_route_rate"],
            ):
                best_router = entry

    if best_router is None:
        raise RuntimeError("Router CV sweep produced no candidate models")
    # Fit final router on all train base items.
    router = DifficultyRouter(
        cheap_model=settings.cheap_model,
        strong_model=settings.strong_model,
        threshold=float(best_router["threshold"]),
    )
    router.fit(questions, labels.tolist(), c_value=float(best_router["c_value"]))
    router.save(ROUTER_OUT)

    # Keep TF-IDF artifact reproducible, and tune cache on the chosen embedder (gemini/hashing/tfidf).
    tfidf_embedder = TfidfEmbedder.fit([r["question"] for r in train_rows])
    tfidf_embedder.save(EMBEDDER_OUT)

    if embedder_backend == "gemini":
        api_key = settings.get_gemini_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when --embedder gemini")
        raw_gemini = GeminiEmbedder(
            api_key,
            model=settings.embedding_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=20.0,
        )
        cache_embedder: Embedder = CachingEmbedder(
            raw_gemini, EMBED_CACHE_OUT, model_tag=settings.embedding_model
        )
        embedder_label = f"gemini:{settings.embedding_model}"
        cache_thresholds = [0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96]
    elif embedder_backend == "tfidf":
        cache_embedder = tfidf_embedder
        embedder_label = "tfidf"
        cache_thresholds = [0.60, 0.65, 0.70, 0.75, 0.80, 0.84, 0.88, 0.92]
    else:
        cache_embedder = HashingEmbedder()
        embedder_label = "hashing"
        cache_thresholds = [0.60, 0.65, 0.70, 0.75, 0.80, 0.84, 0.88, 0.92]

    async def _run_sweep() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        try:
            # Gentle pacing for Gemini embeddings (cached vectors return instantly).
            if isinstance(cache_embedder, CachingEmbedder) and embedding_rpm > 0:
                delay = 60.0 / embedding_rpm
                for row in train_rows:
                    await cache_embedder.embed(row["question"])
                    await asyncio.sleep(delay * 0.05)
            return await sweep_cache_thresholds(train_rows, cache_embedder, cache_thresholds)
        finally:
            aclose = getattr(cache_embedder, "aclose", None)
            if aclose is not None:
                await aclose()

    no_guard_sweep, guard_sweep = asyncio.run(_run_sweep())

    # Require 0 trap wrong hits AND 0 unrelated base collisions; prefer highest recall, then highest threshold.
    safe_candidates = [
        x for x in guard_sweep if x["trap_wrong_hits"] == 0 and x["unrelated_collisions"] == 0
    ]
    if safe_candidates:
        best_cache = max(safe_candidates, key=lambda x: (x["paraphrase_hit_rate"], x["threshold"]))
    else:
        best_cache = min(
            guard_sweep,
            key=lambda x: (
                x["trap_wrong_hits"] + x["unrelated_collisions"],
                -x["paraphrase_hit_rate"],
                -x["threshold"],
            ),
        )

    report = {
        "train_total_rows": len(train_rows),
        "train_base_rows": len(base_rows),
        "selected_embedder": embedder_label,
        "selected_router": best_router,
        "selected_cache": best_cache,
        "router_cv_top5": sorted(router_sweep, key=lambda x: (-x["utility"], -x["cv_f1"]))[:5],
        "cache_sweep_no_guard": no_guard_sweep,
        "cache_sweep_with_guard": guard_sweep,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Saved router -> {ROUTER_OUT} (C={best_router['c_value']}, threshold={best_router['threshold']})")
    print(f"  CV accuracy={best_router['cv_accuracy']:.3f}, hard_recall={best_router['hard_recall']:.3f}, easy_cheap_rate={best_router['easy_cheap_rate']:.3f}")
    print(f"Saved embedder -> {EMBEDDER_OUT} (tuned with {embedder_label})")
    print(f"Selected cache threshold (with polarity guard): {best_cache['threshold']} (para_hit_rate={best_cache['paraphrase_hit_rate']:.3f}, trap_wrong_hits={best_cache['trap_wrong_hits']}/{best_cache['trap_total']}, unrelated={best_cache['unrelated_collisions']}/{best_cache['unrelated_pairs_total']})")
    print(f"Saved report -> {REPORT_OUT}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune router and cache threshold strictly on train.jsonl.")
    parser.add_argument("--embedder", choices=["gemini", "hashing", "tfidf"], default="hashing")
    parser.add_argument("--embedding-rpm", type=float, default=60.0)
    args = parser.parse_args()
    tune(embedder_backend=args.embedder, embedding_rpm=args.embedding_rpm)


if __name__ == "__main__":
    main()
