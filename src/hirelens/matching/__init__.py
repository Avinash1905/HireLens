"""Public exports for HireLens matching protocols and scoring schemas."""

from hirelens.matching.base import (
    CandidateMatcher,
    EmbeddingProvider,
    MatchResult,
    ScoreComponent,
    combine_weighted_scores,
    rank_matches,
)

__all__ = [
    "CandidateMatcher",
    "EmbeddingProvider",
    "MatchResult",
    "ScoreComponent",
    "combine_weighted_scores",
    "rank_matches",
]
