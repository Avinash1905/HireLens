"""Inter-rater agreement metrics and interviewer calibration diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


def quadratic_weighted_kappa(
    rater_a: Sequence[int],
    rater_b: Sequence[int],
    min_rating: int = 1,
    max_rating: int = 5,
) -> float:
    """Compute quadratic-weighted Cohen's kappa between two ordinal raters."""
    if len(rater_a) != len(rater_b):
        raise ValueError("Rating sequences must have the same length.")
    n = len(rater_a)
    if n == 0:
        return 0.0
    num_levels = max_rating - min_rating + 1
    if num_levels <= 1:
        return 1.0

    observed = [[0.0] * num_levels for _ in range(num_levels)]
    hist_a = [0.0] * num_levels
    hist_b = [0.0] * num_levels

    for a, b in zip(rater_a, rater_b):
        ia = max(0, min(num_levels - 1, a - min_rating))
        ib = max(0, min(num_levels - 1, b - min_rating))
        observed[ia][ib] += 1.0
        hist_a[ia] += 1.0
        hist_b[ib] += 1.0

    num = 0.0
    den = 0.0
    scale = float((num_levels - 1) ** 2)
    for i in range(num_levels):
        for j in range(num_levels):
            weight = ((i - j) ** 2) / scale
            expected = (hist_a[i] * hist_b[j]) / n
            num += weight * observed[i][j]
            den += weight * expected

    if den <= 1e-12:
        return 1.0 if num <= 1e-12 else 0.0
    return round(1.0 - (num / den), 4)


@dataclass(frozen=True)
class PairAgreement:
    """Agreement diagnostics between two interviewers on shared evaluations."""

    interviewer_a: str
    interviewer_b: str
    shared_items: int
    exact_agreement: float
    within_one_agreement: float
    mean_abs_diff: float
    qwk: float


@dataclass(frozen=True)
class RaterBiasProfile:
    """Calibration offset summary for one interviewer vs panel average."""

    interviewer_id: str
    num_ratings: int
    mean_score: float
    mean_offset_from_global: float
    std_dev: float
    tendency: str


def compute_pair_agreement(
    interviewer_a: str,
    scores_a: Sequence[int],
    interviewer_b: str,
    scores_b: Sequence[int],
) -> PairAgreement:
    """Summarize exact, within-one, MAD, and QWK agreement for a rater pair."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length.")
    if not scores_a:
        return PairAgreement(interviewer_a, interviewer_b, 0, 0.0, 0.0, 0.0, 0.0)
    n = len(scores_a)
    exact = sum(1 for a, b in zip(scores_a, scores_b) if a == b) / n
    within_one = sum(1 for a, b in zip(scores_a, scores_b) if abs(a - b) <= 1) / n
    mad = sum(abs(a - b) for a, b in zip(scores_a, scores_b)) / n
    kappa = quadratic_weighted_kappa(scores_a, scores_b)
    return PairAgreement(
        interviewer_a=interviewer_a,
        interviewer_b=interviewer_b,
        shared_items=n,
        exact_agreement=round(exact, 4),
        within_one_agreement=round(within_one, 4),
        mean_abs_diff=round(mad, 4),
        qwk=kappa,
    )


def analyze_rater_calibration(
    ratings_by_interviewer: Mapping[str, Sequence[float]],
    tolerance: float = 0.35,
) -> list[RaterBiasProfile]:
    """Identify strict, calibrated, or lenient interviewers against cohort mean."""
    flat = [float(s) for seq in ratings_by_interviewer.values() for s in seq]
    if not flat:
        return []
    global_mean = sum(flat) / len(flat)

    profiles: list[RaterBiasProfile] = []
    for interviewer_id, scores in sorted(ratings_by_interviewer.items()):
        if not scores:
            continue
        vals = [float(s) for s in scores]
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(variance)
        offset = mean - global_mean
        if offset <= -tolerance:
            tendency = "strict"
        elif offset >= tolerance:
            tendency = "lenient"
        else:
            tendency = "calibrated"
        profiles.append(
            RaterBiasProfile(
                interviewer_id=interviewer_id,
                num_ratings=len(vals),
                mean_score=round(mean, 3),
                mean_offset_from_global=round(offset, 3),
                std_dev=round(std, 3),
                tendency=tendency,
            )
        )
    return profiles


def needs_calibration_sync(
    pair_agreements: Sequence[PairAgreement],
    min_qwk: float = 0.55,
    max_mad: float = 0.9,
) -> bool:
    """Return True if any rater pair falls below reliability thresholds."""
    for pair in pair_agreements:
        if pair.shared_items >= 3 and (pair.qwk < min_qwk or pair.mean_abs_diff > max_mad):
            return True
    return False
