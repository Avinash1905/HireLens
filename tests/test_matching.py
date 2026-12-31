"""Unit tests for BM25, vector similarity, hybrid RRF, rubric, and knockout matching."""

from __future__ import annotations

import pytest

from hirelens.matching.hybrid import (
    BM25Index,
    CandidateDocument,
    HybridRetriever,
    RRFConfig,
    cosine_similarity,
    reciprocal_rank_fusion,
)
from hirelens.matching.knockout import (
    KnockoutChecker,
    KnockoutRule,
    KnockoutStatus,
    RuleOperator,
)
from hirelens.matching.rubric_scorer import (
    CurveType,
    MissingPolicy,
    RubricDimension,
    RubricScorer,
)


def test_cosine_similarity_and_mismatch() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], []) == 0.0
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])


def test_bm25_and_hybrid_rrf_ranking() -> None:
    docs = [
        CandidateDocument("c1", "python fastapi kubernetes postgresql", (0.9, 0.1)),
        CandidateDocument("c2", "java spring oracle", (0.1, 0.9)),
        CandidateDocument("c3", "python sql docker", (0.7, 0.3)),
    ]
    bm25 = BM25Index(docs)
    lex = bm25.score_query("python kubernetes")
    assert lex[0][0] == "c1"

    retriever = HybridRetriever(docs, RRFConfig(k=60))
    results = retriever.retrieve("python kubernetes", query_embedding=(0.95, 0.05), top_k=2)
    assert len(results) == 2
    assert results[0].candidate_id == "c1"
    assert "lexical" in results[0].channel_ranks
    assert "semantic" in results[0].channel_ranks


def test_rrf_deduplicates_channel_entries() -> None:
    fused = reciprocal_rank_fusion({"lex": [("c1", 5.0), ("c1", 1.0), ("c2", 3.0)]})
    assert [r.candidate_id for r in fused] == ["c1", "c2"]
    assert fused[0].channel_ranks["lex"] == 1
    assert fused[1].channel_ranks["lex"] == 2


def test_rubric_scorer_curves_missing_policy_and_floor_cap() -> None:
    scorer = RubricScorer(
        dimensions=[
            RubricDimension("skills", weight=0.6, required_floor=0.7),
            RubricDimension("experience", weight=0.4, curve=CurveType.CONCAVE, missing_policy=MissingPolicy.RENORMALIZE),
        ],
        floor_cap=0.45,
    )
    strong = scorer.score_candidate("c1", {"skills": 0.9, "experience": 0.81})
    assert strong.passed_all_floors is True
    assert strong.total_score > 0.85

    capped = scorer.score_candidate("c2", {"skills": 0.4, "experience": 1.0})
    assert capped.passed_all_floors is False
    assert capped.failed_floors == ("skills",)
    assert capped.total_score <= 0.45

    renorm = scorer.score_candidate("c3", {"skills": 0.8, "experience": None})
    assert renorm.missing_dimensions == ("experience",)
    assert renorm.total_score == pytest.approx(0.8)


def test_knockout_checker_pass_fail_review_and_custom() -> None:
    checker = KnockoutChecker(
        [
            KnockoutRule("auth", "work_auth", RuleOperator.EQ, "yes", hard_fail_on_missing=True),
            KnockoutRule("exp", "years", RuleOperator.GTE, 3),
            KnockoutRule("skills", "skills", RuleOperator.ALL_OF, ["python", "sql"]),
            KnockoutRule("custom", "profile", RuleOperator.CUSTOM, predicate=lambda p: bool(p.get("active", True))),
        ]
    )
    ok = checker.evaluate("c1", {"work_auth": "YES", "years": 5, "skills": ["Python", "SQL", "Go"]})
    assert ok.overall_status is KnockoutStatus.PASS
    assert ok.eligible is True

    review = checker.evaluate("c2", {"work_auth": "yes", "skills": ["python", "sql"]})
    assert review.overall_status is KnockoutStatus.REVIEW
    assert review.review_rules == ("exp",)

    fail = checker.evaluate("c3", {"work_auth": "no", "years": 1, "skills": ["java"]})
    assert fail.overall_status is KnockoutStatus.FAIL
    assert set(fail.failed_rules) == {"auth", "exp", "skills"}
