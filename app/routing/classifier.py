"""scikit-learn difficulty router (cheap vs strong model selection)."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from app.routing.features import ComplexityFeatureExtractor

_LR_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


@dataclass(frozen=True)
class RouteDecision:
    tier: Literal["cheap", "strong"]
    model: str
    probability_hard: float
    threshold: float


def build_router_pipeline(*, c_value: float = 2.0, ngram_max: int = 2) -> Pipeline:
    """Create TF-IDF + structural features + LogisticRegression pipeline."""
    features = FeatureUnion(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, ngram_max),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=3000,
                ),
            ),
            (
                "complexity",
                Pipeline(
                    [
                        ("extract", ComplexityFeatureExtractor()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )
    lr_kwargs: dict[str, object] = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42,
    }
    if _LR_SUPPORTS_ALPHA:
        lr_kwargs["alpha"] = 1.0 / c_value
    else:
        lr_kwargs["C"] = c_value
    return Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(**lr_kwargs)),
        ]
    )


class DifficultyRouter:
    """Predicts P(hard | question) and routes to cheap or strong model."""

    def __init__(
        self,
        *,
        pipeline: Pipeline | None = None,
        cheap_model: str = "gemini-2.5-flash-lite",
        strong_model: str = "gemini-2.5-flash",
        threshold: float = 0.50,
    ) -> None:
        self._pipeline = pipeline
        self.cheap_model = cheap_model
        self.strong_model = strong_model
        self.threshold = threshold

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def fit(self, questions: list[str], labels: list[int], *, c_value: float = 2.0) -> None:
        """Fit router pipeline strictly on labelled training questions (0=easy, 1=hard)."""
        pipeline = build_router_pipeline(c_value=c_value)
        pipeline.fit(questions, labels)
        self._pipeline = pipeline

    def predict_proba_hard(self, question: str) -> float:
        if self._pipeline is None:
            # Safe heuristic fallback only if artifact has not been trained yet.
            lowered = question.lower()
            hard_signals = sum(
                1
                for kw in (
                    "compare",
                    "trade-off",
                    "tradeoff",
                    "design",
                    "architect",
                    "debug",
                    "race condition",
                    "deadlock",
                    "prove",
                    "complexity",
                    "optimize",
                    "distributed",
                )
                if kw in lowered
            )
            score = min(0.95, 0.2 + 0.25 * hard_signals + (0.2 if len(question.split()) > 22 else 0.0))
            return round(score, 4)
        proba = float(self._pipeline.predict_proba([question])[0][1])
        return round(proba, 4)

    def route(self, question: str) -> RouteDecision:
        p_hard = self.predict_proba_hard(question)
        if p_hard >= self.threshold:
            return RouteDecision(
                tier="strong",
                model=self.strong_model,
                probability_hard=p_hard,
                threshold=self.threshold,
            )
        return RouteDecision(
            tier="cheap",
            model=self.cheap_model,
            probability_hard=p_hard,
            threshold=self.threshold,
        )

    def save(self, path: str | Path) -> None:
        if self._pipeline is None:
            raise ValueError("Cannot save an untrained DifficultyRouter")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self._pipeline,
                "threshold": self.threshold,
            },
            target,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        cheap_model: str,
        strong_model: str,
        threshold_override: float | None = None,
    ) -> DifficultyRouter:
        target = Path(path)
        if not target.exists():
            return cls(
                pipeline=None,
                cheap_model=cheap_model,
                strong_model=strong_model,
                threshold=0.50 if threshold_override is None else threshold_override,
            )
        payload = joblib.load(target)
        saved_threshold = float(payload.get("threshold", 0.50))
        return cls(
            pipeline=payload["pipeline"],
            cheap_model=cheap_model,
            strong_model=strong_model,
            threshold=saved_threshold if threshold_override is None else threshold_override,
        )
