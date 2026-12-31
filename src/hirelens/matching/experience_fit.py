"""Asymmetric years-of-experience fit curve and domain recency scoring.

Scores candidates smoothly across three zones: below minimum target (logistic
or power ramp), inside the target band (full score plateau), and above maximum
target (optional gentle over-qualification decay).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence


class ExperienceBand(str, Enum):
    """Categorical fit classification for candidate experience."""

    UNDER_QUALIFIED = "under_qualified"
    SLIGHTLY_BELOW = "slightly_below"
    OPTIMAL = "optimal"
    SLIGHTLY_ABOVE = "slightly_above"
    OVER_QUALIFIED = "over_qualified"


@dataclass(frozen=True)
class RoleExperienceTarget:
    """Target experience band and curve shape parameters for a job role."""

    min_years: float
    preferred_years: float | None = None
    max_years: float | None = None
    under_steepness: float = 1.6
    over_decay_rate: float = 0.08
    over_floor: float = 0.55
    hard_min_years: float | None = None
    domain_weight: float = 0.45

    def __post_init__(self) -> None:
        if self.min_years < 0.0:
            raise ValueError("min_years must be >= 0")
        if self.preferred_years is not None and self.preferred_years < self.min_years:
            raise ValueError("preferred_years must be >= min_years")
        if self.max_years is not None and self.max_years < self.min_years:
            raise ValueError("max_years must be >= min_years")
        if not 0.0 <= self.over_floor <= 1.0:
            raise ValueError("over_floor must be in [0, 1]")
        if not 0.0 <= self.domain_weight <= 1.0:
            raise ValueError("domain_weight must be in [0, 1]")


@dataclass(frozen=True)
class ExperienceSpell:
    """Single role history entry used to calculate effective recency-weighted years."""

    years: float
    years_ago_ended: float = 0.0
    is_relevant_domain: bool = True
    relevance_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.years < 0.0 or self.years_ago_ended < 0.0:
            raise ValueError("Experience durations cannot be negative")
        if not 0.0 <= self.relevance_multiplier <= 1.5:
            raise ValueError("relevance_multiplier must be in [0, 1.5]")


@dataclass(frozen=True)
class ExperienceFitResult:
    """Detailed fit score and explanation for candidate experience."""

    score: float
    total_years_score: float
    domain_years_score: float | None
    effective_years: float
    effective_domain_years: float | None
    band: ExperienceBand
    delta_from_min: float
    explanation: str


def infer_seniority_level(years: float) -> str:
    """Map total effective years of experience to a standard seniority label."""
    if years < 1.0:
        return "entry"
    if years < 3.0:
        return "junior"
    if years < 6.0:
        return "mid"
    if years < 10.0:
        return "senior"
    if years < 14.0:
        return "staff"
    return "principal"


def compute_effective_years(
    spells: Sequence[ExperienceSpell],
    half_life_years: float = 8.0,
) -> tuple[float, float]:
    """Compute (total_effective_years, relevant_domain_effective_years).

    Past roles are decayed exponentially based on how long ago they ended so
    recent hands-on work contributes more strongly than dated roles.
    """
    if half_life_years <= 0.0:
        raise ValueError("half_life_years must be > 0")
    total = 0.0
    domain = 0.0
    decay_lambda = math.log(2.0) / half_life_years
    for spell in spells:
        recency = math.exp(-decay_lambda * spell.years_ago_ended)
        weighted = spell.years * recency * spell.relevance_multiplier
        total += weighted
        if spell.is_relevant_domain:
            domain += weighted
    return round(total, 3), round(domain, 3)


def curve_score(years: float, target: RoleExperienceTarget) -> tuple[float, ExperienceBand]:
    """Evaluate the asymmetric experience fit curve for a given year count."""
    if years < 0.0:
        raise ValueError("Candidate years cannot be negative")
    if target.hard_min_years is not None and years < target.hard_min_years:
        return 0.0, ExperienceBand.UNDER_QUALIFIED

    preferred = target.preferred_years if target.preferred_years is not None else target.min_years
    upper = target.max_years

    if years < target.min_years:
        ratio = years / target.min_years if target.min_years > 0.0 else 1.0
        score = ratio ** target.under_steepness
        gap = target.min_years - years
        band = ExperienceBand.SLIGHTLY_BELOW if gap <= 1.5 else ExperienceBand.UNDER_QUALIFIED
        return round(max(0.0, min(1.0, score)), 6), band

    if years < preferred:
        span = preferred - target.min_years
        progress = (years - target.min_years) / span if span > 0.0 else 1.0
        score = 0.90 + 0.10 * progress
        return round(score, 6), ExperienceBand.OPTIMAL

    if upper is None or years <= upper:
        return 1.0, ExperienceBand.OPTIMAL

    excess = years - upper
    decayed = target.over_floor + (1.0 - target.over_floor) * math.exp(
        -target.over_decay_rate * excess
    )
    band = ExperienceBand.SLIGHTLY_ABOVE if excess <= 3.0 else ExperienceBand.OVER_QUALIFIED
    return round(max(target.over_floor, min(1.0, decayed)), 6), band


def score_experience_fit(
    total_years: float,
    target: RoleExperienceTarget,
    domain_years: float | None = None,
) -> ExperienceFitResult:
    """Score candidate experience against a role target with optional domain blend."""
    total_score, band = curve_score(total_years, target)
    domain_score: float | None = None

    if domain_years is not None:
        domain_target = RoleExperienceTarget(
            min_years=target.min_years * 0.7,
            preferred_years=(
                target.preferred_years * 0.7 if target.preferred_years is not None else None
            ),
            max_years=None,
            under_steepness=target.under_steepness,
            over_decay_rate=0.0,
            over_floor=1.0,
            hard_min_years=None,
        )
        domain_score, _ = curve_score(domain_years, domain_target)
        combined = (1.0 - target.domain_weight) * total_score + target.domain_weight * domain_score
    else:
        combined = total_score

    delta = round(total_years - target.min_years, 2)
    if band == ExperienceBand.OPTIMAL:
        explanation = f"{total_years:.1f} yrs meets target band (min {target.min_years:.1f} yrs)."
    elif delta < 0:
        explanation = f"{total_years:.1f} yrs is {abs(delta):.1f} yrs below target minimum ({target.min_years:.1f} yrs)."
    else:
        upper = target.max_years if target.max_years is not None else target.min_years
        explanation = (
            f"{total_years:.1f} yrs exceeds target upper bound ({upper:.1f} yrs); "
            f"mild decay applied."
        )
    if domain_years is not None:
        explanation += f" Relevant domain experience: {domain_years:.1f} yrs."

    return ExperienceFitResult(
        score=round(max(0.0, min(1.0, combined)), 6),
        total_years_score=total_score,
        domain_years_score=domain_score,
        effective_years=round(total_years, 3),
        effective_domain_years=None if domain_years is None else round(domain_years, 3),
        band=band,
        delta_from_min=delta,
        explanation=explanation,
    )
