"""Aggregate multi-interviewer panel feedback into a unified scorecard."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .base import HireSignal, InterviewFeedback


@dataclass(frozen=True)
class CompetencySummary:
    """Aggregated statistics for one competency across interviewers."""

    competency: str
    weighted_mean: float
    raw_mean: float
    min_score: int
    max_score: int
    spread: int
    num_raters: int


@dataclass(frozen=True)
class PanelScorecard:
    """Roll-up of all interviewer submissions for a candidate."""

    candidate_id: str
    panel_size: int
    weighted_signal_score: float
    weighted_competency_score: float
    blended_score: float
    consensus_signal: HireSignal
    signal_counts: dict[str, int]
    competencies: tuple[CompetencySummary, ...]
    has_strong_no_veto: bool
    split_decision: bool
    strengths: tuple[str, ...]
    concerns: tuple[str, ...]


def _score_to_signal(value: float, has_veto: bool) -> HireSignal:
    if has_veto and value < 3.8:
        return HireSignal.NO_HIRE
    if value >= 4.45:
        return HireSignal.STRONG_HIRE
    if value >= 3.8:
        return HireSignal.HIRE
    if value >= 3.2:
        return HireSignal.LEAN_YES
    if value >= 2.5:
        return HireSignal.LEAN_NO
    if value >= 1.7:
        return HireSignal.NO_HIRE
    return HireSignal.STRONG_NO


def aggregate_scorecard(
    records: Sequence[InterviewFeedback],
    competency_weights: Mapping[str, float] | None = None,
    signal_weight: float = 0.5,
) -> PanelScorecard:
    """Combine interviewer feedback records into a calibrated ``PanelScorecard``."""
    if not records:
        raise ValueError("Cannot aggregate a scorecard from empty feedback records.")
    if not 0.0 <= signal_weight <= 1.0:
        raise ValueError("signal_weight must be in [0.0, 1.0].")

    candidate_id = records[0].candidate_id
    weights_map = {k.strip().lower(): max(0.0, float(v)) for k, v in (competency_weights or {}).items()}

    signal_counter = Counter(r.signal.value for r in records)
    total_conf = sum(max(0.1, r.confidence) for r in records)
    weighted_signal = sum(r.signal.numeric_value * max(0.1, r.confidence) for r in records) / total_conf

    comp_buckets: dict[str, list[tuple[int, float]]] = {}
    all_strengths: list[str] = []
    all_concerns: list[str] = []

    for rec in records:
        conf = max(0.1, rec.confidence)
        for comp, score in rec.competency_scores.items():
            key = comp.strip().lower()
            comp_buckets.setdefault(key, []).append((score, conf))
        all_strengths.extend(s.strip() for s in rec.strengths if s.strip())
        all_concerns.extend(c.strip() for c in rec.concerns if c.strip())

    comp_summaries: list[CompetencySummary] = []
    comp_weighted_num = 0.0
    comp_weighted_den = 0.0

    for comp in sorted(comp_buckets):
        pairs = comp_buckets[comp]
        scores_only = [s for s, _ in pairs]
        c_conf = sum(w for _, w in pairs)
        w_mean = sum(s * w for s, w in pairs) / c_conf
        r_mean = sum(scores_only) / len(scores_only)
        min_s, max_s = min(scores_only), max(scores_only)
        comp_summaries.append(
            CompetencySummary(
                competency=comp,
                weighted_mean=round(w_mean, 3),
                raw_mean=round(r_mean, 3),
                min_score=min_s,
                max_score=max_s,
                spread=max_s - min_s,
                num_raters=len(pairs),
            )
        )
        cw = weights_map.get(comp, 1.0)
        comp_weighted_num += w_mean * cw
        comp_weighted_den += cw

    weighted_comp = (
        comp_weighted_num / comp_weighted_den if comp_weighted_den > 0.0 else weighted_signal
    )
    blended = signal_weight * weighted_signal + (1.0 - signal_weight) * weighted_comp
    has_veto = any(r.signal == HireSignal.STRONG_NO for r in records)
    sig_values = [r.signal.numeric_value for r in records]
    split = (max(sig_values) - min(sig_values)) >= 2.0

    dedup_strengths = tuple(dict.fromkeys(all_strengths))
    dedup_concerns = tuple(dict.fromkeys(all_concerns))

    return PanelScorecard(
        candidate_id=candidate_id,
        panel_size=len(records),
        weighted_signal_score=round(weighted_signal, 3),
        weighted_competency_score=round(weighted_comp, 3),
        blended_score=round(blended, 3),
        consensus_signal=_score_to_signal(blended, has_veto),
        signal_counts=dict(signal_counter),
        competencies=tuple(comp_summaries),
        has_strong_no_veto=has_veto,
        split_decision=split,
        strengths=dedup_strengths,
        concerns=dedup_concerns,
    )
