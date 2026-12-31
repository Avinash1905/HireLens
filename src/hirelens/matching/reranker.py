"""Diversity-aware Maximal Marginal Relevance (MMR) candidate shortlist reranker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ShortlistCandidate:
    """Candidate representation scored before diversity reranking."""

    candidate_id: str
    relevance_score: float
    skills: frozenset[str] = field(default_factory=frozenset)
    domains: frozenset[str] = field(default_factory=frozenset)
    seniority: str = ""
    group_key: str = ""


@dataclass(frozen=True)
class RankedEntry:
    """Single candidate slot produced by MMR reranking."""

    rank: int
    candidate_id: str
    relevance_score: float
    max_similarity_to_selected: float
    mmr_score: float


@dataclass(frozen=True)
class RerankSummary:
    """Output of MMR reranking including diversity diagnostics."""

    ranked: tuple[RankedEntry, ...]
    mean_relevance: float
    mean_pairwise_similarity: float
    unique_domains: int
    lambda_param: float


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def candidate_similarity(
    a: ShortlistCandidate,
    b: ShortlistCandidate,
    skill_weight: float = 0.65,
    domain_weight: float = 0.25,
    seniority_weight: float = 0.10,
) -> float:
    """Compute bounded similarity in [0.0, 1.0] between two candidates."""
    total_w = skill_weight + domain_weight + seniority_weight
    if total_w <= 0.0:
        raise ValueError("Similarity weights must sum to a positive value.")
    skill_sim = _jaccard(
        frozenset(s.strip().lower() for s in a.skills),
        frozenset(s.strip().lower() for s in b.skills),
    )
    domain_sim = _jaccard(
        frozenset(d.strip().lower() for d in a.domains),
        frozenset(d.strip().lower() for d in b.domains),
    )
    sen_sim = (
        1.0
        if a.seniority and b.seniority and a.seniority.strip().lower() == b.seniority.strip().lower()
        else 0.0
    )
    sim = (skill_sim * skill_weight + domain_sim * domain_weight + sen_sim * seniority_weight) / total_w
    return round(max(0.0, min(1.0, sim)), 6)


def _normalize_relevance(candidates: Sequence[ShortlistCandidate]) -> dict[str, float]:
    scores = [c.relevance_score for c in candidates]
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return {c.candidate_id: 1.0 for c in candidates}
    return {c.candidate_id: (c.relevance_score - lo) / (hi - lo) for c in candidates}


def mmr_rerank(
    candidates: Sequence[ShortlistCandidate],
    top_k: int = 10,
    lambda_param: float = 0.7,
    max_per_group: int | None = None,
    group_counts_seed: Mapping[str, int] | None = None,
) -> RerankSummary:
    """Select a diverse top-k shortlist using Maximal Marginal Relevance.

    Higher ``lambda_param`` favors pure relevance; lower values push diversity.
    """
    if not 0.0 <= lambda_param <= 1.0:
        raise ValueError("lambda_param must be within [0.0, 1.0].")
    if top_k <= 0 or not candidates:
        return RerankSummary((), 0.0, 0.0, 0, lambda_param)

    limit = min(top_k, len(candidates))
    norm_rel = _normalize_relevance(candidates)
    remaining = list(candidates)
    selected: list[ShortlistCandidate] = []
    entries: list[RankedEntry] = []
    group_counts: dict[str, int] = dict(group_counts_seed or {})

    while remaining and len(selected) < limit:
        best_idx: int | None = None
        best_mmr = -1e9
        best_sim = 0.0

        for idx, cand in enumerate(remaining):
            if max_per_group is not None and cand.group_key:
                if group_counts.get(cand.group_key, 0) >= max_per_group:
                    continue
            max_sim = max((candidate_similarity(cand, s) for s in selected), default=0.0)
            mmr = lambda_param * norm_rel[cand.candidate_id] - (1.0 - lambda_param) * max_sim
            if mmr > best_mmr or (
                abs(mmr - best_mmr) < 1e-9 and cand.relevance_score > remaining[best_idx].relevance_score
                if best_idx is not None
                else False
            ):
                best_mmr = mmr
                best_sim = max_sim
                best_idx = idx

        if best_idx is None:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        if chosen.group_key:
            group_counts[chosen.group_key] = group_counts.get(chosen.group_key, 0) + 1
        entries.append(
            RankedEntry(
                rank=len(selected),
                candidate_id=chosen.candidate_id,
                relevance_score=round(chosen.relevance_score, 4),
                max_similarity_to_selected=round(best_sim, 4),
                mmr_score=round(best_mmr, 4),
            )
        )

    pair_sims = [
        candidate_similarity(selected[i], selected[j])
        for i in range(len(selected))
        for j in range(i + 1, len(selected))
    ]
    mean_rel = round(sum(c.relevance_score for c in selected) / len(selected), 4) if selected else 0.0
    mean_sim = round(sum(pair_sims) / len(pair_sims), 4) if pair_sims else 0.0
    unique_domains = len({d.strip().lower() for c in selected for d in c.domains})

    return RerankSummary(
        ranked=tuple(entries),
        mean_relevance=mean_rel,
        mean_pairwise_similarity=mean_sim,
        unique_domains=unique_domains,
        lambda_param=lambda_param,
    )
