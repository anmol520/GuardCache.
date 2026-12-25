"""Deterministic rubric-based grader for LLM Gateway evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    score: float
    matched_slots: int
    total_slots: int
    missing: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    method: str = "deterministic_rubric_v1"


def _term_matches(text_lower: str, term: str, *, exact_end: bool = True) -> bool:
    t = term.strip().lower()
    if not t:
        return False
    # Always anchor word start when alphanumeric.
    # For expected concept terms of length >= 4, allow inflectional suffixes (e.g. pivot/pivots,
    # 500/500ms, compensat/compensation) while keeping forbidden checks strict on both ends.
    left = r"\b" if t[0].isalnum() else ""
    if not exact_end and t.isdigit():
        # Match "500" or "500ms" / "500GB" while rejecting "5000" or "5001".
        right = r"(?:ms|s|ns|us|kb|mb|gb|tb|k|m|b|x|%)?\b"
    elif exact_end or len(t) <= 3 or not t[-1].isalnum():
        right = r"\b" if t[-1].isalnum() else ""
    else:
        right = ""
    pattern = f"{left}{re.escape(t)}{right}"
    return bool(re.search(pattern, text_lower))


def grade_answer(answer: str, grading: dict[str, Any]) -> GradeResult:
    """Grade an LLM answer deterministically against a question's rubric.

    Rubric schema:
      - expected_all: list of str or list[str] (each inner list is an OR synonym slot).
      - expected_any: optional list of str; counts as 1 slot if non-empty.
      - forbidden: optional list of str; any match triggers an immediate fail (score=0.0).
      - regex_all: optional list of regex patterns (case-insensitive).
    """
    text = (answer or "").lower()
    forbidden_terms: list[str] = list(grading.get("forbidden") or [])
    forbidden_hits = [
        term for term in forbidden_terms if _term_matches(text, term, exact_end=True)
    ]
    if forbidden_hits:
        return GradeResult(
            passed=False,
            score=0.0,
            matched_slots=0,
            total_slots=max(1, len(grading.get("expected_all") or [])),
            missing=[],
            forbidden_hits=forbidden_hits,
        )

    expected_all = list(grading.get("expected_all") or [])
    expected_any = list(grading.get("expected_any") or [])
    regex_all = list(grading.get("regex_all") or [])

    total_slots = 0
    matched_slots = 0
    missing: list[str] = []

    for slot in expected_all:
        total_slots += 1
        if isinstance(slot, list):
            if any(_term_matches(text, opt, exact_end=False) for opt in slot):
                matched_slots += 1
            else:
                missing.append(" OR ".join(slot))
        else:
            if _term_matches(text, str(slot), exact_end=False):
                matched_slots += 1
            else:
                missing.append(str(slot))

    if expected_any:
        total_slots += 1
        if any(_term_matches(text, opt, exact_end=False) for opt in expected_any):
            matched_slots += 1
        else:
            missing.append("ANY(" + ", ".join(expected_any) + ")")

    for pattern in regex_all:
        total_slots += 1
        if re.search(pattern, answer or "", re.IGNORECASE):
            matched_slots += 1
        else:
            missing.append(f"REGEX({pattern})")

    if total_slots == 0:
        return GradeResult(passed=bool(text.strip()), score=1.0 if text.strip() else 0.0, matched_slots=0, total_slots=0)

    score = round(matched_slots / total_slots, 4)
    return GradeResult(
        passed=(matched_slots == total_slots),
        score=score,
        matched_slots=matched_slots,
        total_slots=total_slots,
        missing=missing,
    )
