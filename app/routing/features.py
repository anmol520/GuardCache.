"""Lightweight structural and domain complexity features for the difficulty router."""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_WORD_RE = re.compile(r"\b[\w'-]+\b")
_REASONING_RE = re.compile(
    r"\b("
    r"compare|contrast|trade[- ]?off|architect|design|debug|diagnose|root cause|"
    r"prove|derive|complexity|optimize|bottleneck|race condition|deadlock|"
    r"consistency|distributed|partition|consensus|migration|scale|scalability|"
    r"failure mode|edge case|security|vulnerability|threat|mitigate|evaluate|"
    r"why does|how would you|step[- ]by[- ]step|multi[- ]step|given that|"
    r"calculate|estimate|probability|expected value|dynamic programming|"
    r"refactor|benchmark|p95|p99|latency budget|sla|slo|zero[- ]downtime"
    r")\b",
    re.IGNORECASE,
)
_CODE_SQL_RE = re.compile(
    r"(```|SELECT\s+.+\s+FROM|INSERT\s+INTO|UPDATE\s+\w+\s+SET|def\s+\w+\(|"
    r"async\s+def|class\s+\w+|=>|->|O\([nlogk1\s^+]+\))",
    re.IGNORECASE,
)
_SIMPLE_LOOKUP_RE = re.compile(
    r"^(what is|what does|define|who wrote|who created|when was|how do i|"
    r"which port|what port|what status code|command to|syntax for|convert)\b",
    re.IGNORECASE,
)

FEATURE_NAMES = [
    "word_count",
    "char_count",
    "sentence_count",
    "question_mark_count",
    "comma_count",
    "reasoning_keyword_count",
    "has_code_or_sql",
    "starts_with_simple_lookup",
    "constraint_marker_count",
    "avg_word_length",
]

_CONSTRAINT_RE = re.compile(
    r"\b(without|must|should not|cannot|only if|at least|at most|both|neither|"
    r"concurrent|atomic|idempotent|backwards? compatible|strictly|under \d+)\b",
    re.IGNORECASE,
)


def extract_complexity_vector(text: str) -> list[float]:
    stripped = text.strip()
    words = _WORD_RE.findall(stripped)
    word_count = len(words)
    char_count = len(stripped)
    sentence_count = max(1, len(re.findall(r"[.!?]+", stripped)))
    q_marks = stripped.count("?")
    commas = stripped.count(",")
    reasoning_hits = len(_REASONING_RE.findall(stripped))
    has_code = 1.0 if _CODE_SQL_RE.search(stripped) else 0.0
    simple_start = 1.0 if _SIMPLE_LOOKUP_RE.search(stripped) else 0.0
    constraints = len(_CONSTRAINT_RE.findall(stripped))
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    return [
        float(word_count),
        float(char_count),
        float(sentence_count),
        float(q_marks),
        float(commas),
        float(reasoning_hits),
        has_code,
        simple_start,
        float(constraints),
        avg_word_len,
    ]


class ComplexityFeatureExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn compatible transformer extracting numeric complexity features."""

    def fit(self, X: list[str], y: object = None) -> ComplexityFeatureExtractor:  # noqa: N803
        return self

    def transform(self, X: list[str]) -> np.ndarray:  # noqa: N803
        return np.asarray([extract_complexity_vector(text) for text in X], dtype=np.float64)
