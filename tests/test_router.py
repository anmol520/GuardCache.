"""Tests for DifficultyRouter training, threshold behavior, and persistence."""

from __future__ import annotations

from pathlib import Path

from app.routing.classifier import DifficultyRouter
from app.routing.features import extract_complexity_vector


def test_feature_extractor_dimensions_and_signals() -> None:
    simple = extract_complexity_vector("What is HTTP?")
    hard = extract_complexity_vector(
        "Compare ACID vs BASE trade-offs and design a distributed lock without deadlock "
        "under network partition. Include SQL `SELECT * FROM locks`."
    )
    assert len(simple) == len(hard) == 10
    assert hard[5] > simple[5]  # reasoning keywords
    assert hard[6] == 1.0  # code/SQL marker


def test_router_fit_save_load_and_threshold(tmp_path: Path) -> None:
    questions = [
        "What port does HTTPS use?",
        "What does DNS stand for?",
        "Define JSON.",
        "How do I list files in Linux?",
        "What HTTP code means Not Found?",
        "Convert 1 GB to MB.",
        "Compare optimistic vs pessimistic locking trade-offs in high-contention Postgres workloads.",
        "Debug a subtle race condition and deadlock in an async Redis cache refresh pipeline.",
        "Design a zero-downtime database migration strategy for a 500GB partitioned table.",
        "Prove the time complexity of merge sort and contrast its memory trade-offs with quicksort.",
        "Architect a multi-region rate limiter balancing consistency, latency budget, and partition tolerance.",
        "Diagnose why P99 tail latency spikes under GC pressure and propose mitigations.",
    ]
    labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

    router = DifficultyRouter(cheap_model="m-cheap", strong_model="m-strong", threshold=0.5)
    router.fit(questions, labels)
    artifact = tmp_path / "router.joblib"
    router.save(artifact)

    loaded = DifficultyRouter.load(artifact, cheap_model="m-cheap", strong_model="m-strong")
    assert loaded.is_loaded is True

    easy_dec = loaded.route("What port does SSH use?")
    hard_dec = loaded.route(
        "Design a distributed queue architecture and debug deadlock trade-offs under high latency."
    )
    assert easy_dec.tier == "cheap"
    assert easy_dec.model == "m-cheap"
    assert hard_dec.tier == "strong"
    assert hard_dec.model == "m-strong"

    # Raising threshold strictly to 0.99 forces cheap tier.
    strict = DifficultyRouter.load(
        artifact, cheap_model="m-cheap", strong_model="m-strong", threshold_override=0.99
    )
    assert strict.route("Compare trade-offs").tier == "cheap"
