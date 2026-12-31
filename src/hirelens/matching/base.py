"""Scoring schema, matcher protocols, and weighted ensemble helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Protocol, Sequence, runtime_checkable

from hirelens.core.utils import clamp
from hirelens.parsing.base import JobDescription, ResumeDocument


@dataclass(frozen=True)
class ScoreComponent:
    """Explainable sub-score contributing to an overall match score."""

    name: str
    score: float
    weight: float = 1.0
    explanation: str = ""
    evidence: List[str] = field(default_factory=list)


@dataclass
class MatchResult:
    """Structured score and explanation comparing a candidate to a job."""

    candidate_id: str
    job_id: str
    overall_score: float
    matcher_name: str
    components: List[ScoreComponent] = field(default_factory=list)
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    partial_skills: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this match result into a plain dictionary."""
        return asdict(self)


@runtime_checkable
class CandidateMatcher(Protocol):
    """Protocol implemented by all candidate-to-JD matching strategies."""

    name: str

    def score(self, resume: ResumeDocument, job: JobDescription) -> MatchResult:
        """Compute a normalized ``[0.0, 1.0]`` match result."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by deterministic or model-backed text embedders."""

    dimension: int

    def embed(self, text: str) -> List[float]:
        """Embed a single document into a dense float vector."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed multiple documents in order."""
        ...


def combine_weighted_scores(components: Sequence[ScoreComponent]) -> float:
    """Return the normalized weighted average of ``ScoreComponent`` entries."""
    total_weight = sum(max(0.0, comp.weight) for comp in components)
    if total_weight <= 0.0:
        return 0.0
    weighted = sum(clamp(comp.score, 0.0, 1.0) * max(0.0, comp.weight) for comp in components)
    return round(clamp(weighted / total_weight, 0.0, 1.0), 4)


def rank_matches(results: Sequence[MatchResult], *, top_k: int | None = None) -> List[MatchResult]:
    """Sort match results descending by score, breaking ties by candidate_id."""
    ordered = sorted(results, key=lambda r: (-r.overall_score, r.candidate_id))
    return ordered[:top_k] if top_k is not None else ordered
