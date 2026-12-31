"""Offline ranking evaluation metrics for candidate matching quality."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k ranked items that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant_ids)
    return hits / len(top)


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant items retrieved within top-k."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in relevant_ids)
    return hits / len(relevant_ids)


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Return 1.0 if at least one relevant item appears in top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be positive.")
    return 1.0 if any(item in relevant_ids for item in ranked_ids[:k]) else 0.0


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Reciprocal of the 1-based rank of the first relevant item."""
    for idx, item in enumerate(ranked_ids, start=1):
        if item in relevant_ids:
            return 1.0 / idx
    return 0.0


def dcg_at_k(ranked_ids: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Discounted Cumulative Gain using logarithmic base-2 discounting."""
    if k <= 0:
        raise ValueError("k must be positive.")
    score = 0.0
    for idx, item in enumerate(ranked_ids[:k], start=1):
        rel = max(0.0, float(gains.get(item, 0.0)))
        if rel > 0.0:
            score += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    return score


def ndcg_at_k(ranked_ids: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cutoff k."""
    if k <= 0:
        raise ValueError("k must be positive.")
    ideal_gains = sorted((max(0.0, float(v)) for v in gains.values()), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_gains, start=1))
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, gains, k) / idcg


@dataclass(frozen=True)
class QueryJudgment:
    """Ground-truth graded relevance labels for one role search query."""

    query_id: str
    ranked_ids: tuple[str, ...]
    relevance_gains: dict[str, float]
    binary_threshold: float = 1.0

    def relevant_set(self) -> set[str]:
        return {cid for cid, gain in self.relevance_gains.items() if gain >= self.binary_threshold}


@dataclass(frozen=True)
class RankingEvalReport:
    """Aggregated ranking metrics across a benchmark set of role queries."""

    num_queries: int
    k: int
    mrr: float
    mean_ndcg_at_k: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_hit_at_k: float


def evaluate_ranking(judgments: Sequence[QueryJudgment], k: int = 5) -> RankingEvalReport:
    """Compute macro-averaged MRR, NDCG@K, P@K, R@K, and Hit@K."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not judgments:
        return RankingEvalReport(0, k, 0.0, 0.0, 0.0, 0.0, 0.0)

    mrr_sum = 0.0
    ndcg_sum = 0.0
    prec_sum = 0.0
    rec_sum = 0.0
    hit_sum = 0.0

    for j in judgments:
        rel_set = j.relevant_set()
        mrr_sum += reciprocal_rank(j.ranked_ids, rel_set)
        ndcg_sum += ndcg_at_k(j.ranked_ids, j.relevance_gains, k)
        prec_sum += precision_at_k(j.ranked_ids, rel_set, k)
        rec_sum += recall_at_k(j.ranked_ids, rel_set, k)
        hit_sum += hit_rate_at_k(j.ranked_ids, rel_set, k)

    n = len(judgments)
    return RankingEvalReport(
        num_queries=n,
        k=k,
        mrr=round(mrr_sum / n, 4),
        mean_ndcg_at_k=round(ndcg_sum / n, 4),
        mean_precision_at_k=round(prec_sum / n, 4),
        mean_recall_at_k=round(rec_sum / n, 4),
        mean_hit_at_k=round(hit_sum / n, 4),
    )


def compare_reports(baseline: RankingEvalReport, candidate: RankingEvalReport) -> dict[str, float]:
    """Return metric deltas (candidate - baseline) for A/B ranker evaluation."""
    return {
        "mrr_delta": round(candidate.mrr - baseline.mrr, 4),
        "ndcg_at_k_delta": round(candidate.mean_ndcg_at_k - baseline.mean_ndcg_at_k, 4),
        "precision_at_k_delta": round(candidate.mean_precision_at_k - baseline.mean_precision_at_k, 4),
        "recall_at_k_delta": round(candidate.mean_recall_at_k - baseline.mean_recall_at_k, 4),
        "hit_at_k_delta": round(candidate.mean_hit_at_k - baseline.mean_hit_at_k, 4),
    }
