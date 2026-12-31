"""Structured explanation builder for candidate-role match scores."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class MatchTier(str, Enum):
    """Recommendation band derived from overall weighted match score."""

    STRONG_MATCH = "strong_match"
    GOOD_MATCH = "good_match"
    PARTIAL_MATCH = "partial_match"
    WEAK_MATCH = "weak_match"


@dataclass(frozen=True)
class ScoreFactor:
    """Single normalized matching dimension contributing to the final score."""

    name: str
    score: float
    weight: float
    evidence: str = ""
    blocker: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Factor '{self.name}' score must be in [0.0, 1.0].")
        if self.weight < 0.0:
            raise ValueError(f"Factor '{self.name}' weight must be non-negative.")

    @property
    def weighted_value(self) -> float:
        return self.score * self.weight


@dataclass(frozen=True)
class FactorContribution:
    """Normalized contribution breakdown for reporting."""

    name: str
    raw_score: float
    weight_share: float
    contribution: float
    status: str
    evidence: str


@dataclass(frozen=True)
class MatchExplanation:
    """Complete human-readable rationale for a candidate-role match."""

    candidate_id: str
    role_id: str
    overall_score: float
    tier: MatchTier
    contributions: tuple[FactorContribution, ...]
    strengths: tuple[str, ...]
    concerns: tuple[str, ...]
    blockers: tuple[str, ...]
    summary: str

    def to_markdown(self) -> str:
        """Render the match explanation as concise markdown for recruiters."""
        lines = [
            f"### Match Rationale: `{self.candidate_id}` -> `{self.role_id}`",
            f"**Score:** {self.overall_score:.1%} ({self.tier.value.replace('_', ' ').title()})",
            "",
            self.summary,
        ]
        if self.strengths:
            lines.extend(["", "**Strengths:**", *[f"- {s}" for s in self.strengths]])
        if self.concerns:
            lines.extend(["", "**Gaps / Considerations:**", *[f"- {c}" for c in self.concerns]])
        if self.blockers:
            lines.extend(["", "**Hard Blockers:**", *[f"- {b}" for b in self.blockers]])
        return "\n".join(lines)


def _classify_tier(score: float, has_blocker: bool) -> MatchTier:
    if has_blocker:
        return MatchTier.WEAK_MATCH
    if score >= 0.82:
        return MatchTier.STRONG_MATCH
    if score >= 0.68:
        return MatchTier.GOOD_MATCH
    if score >= 0.50:
        return MatchTier.PARTIAL_MATCH
    return MatchTier.WEAK_MATCH


def _factor_status(score: float, blocker: bool) -> str:
    if blocker:
        return "blocker"
    if score >= 0.80:
        return "strong"
    if score >= 0.60:
        return "solid"
    if score >= 0.40:
        return "mixed"
    return "weak"


def build_match_explanation(
    candidate_id: str,
    role_id: str,
    factors: Sequence[ScoreFactor],
    extra_notes: Mapping[str, str] | None = None,
) -> MatchExplanation:
    """Aggregate scored factors into a structured, transparent rationale."""
    if not factors:
        return MatchExplanation(
            candidate_id=candidate_id,
            role_id=role_id,
            overall_score=0.0,
            tier=MatchTier.WEAK_MATCH,
            contributions=(),
            strengths=(),
            concerns=("No matching signals were provided.",),
            blockers=(),
            summary="Insufficient data to evaluate candidate-role alignment.",
        )

    total_weight = sum(f.weight for f in factors)
    if total_weight <= 0.0:
        raise ValueError("At least one factor must have a positive weight.")

    contributions: list[FactorContribution] = []
    strengths: list[str] = []
    concerns: list[str] = []
    blockers: list[str] = []
    overall = 0.0

    for factor in factors:
        share = factor.weight / total_weight
        contrib = factor.score * share
        overall += contrib
        status = _factor_status(factor.score, factor.blocker)
        note = factor.evidence.strip() or (extra_notes or {}).get(factor.name, "").strip()
        label = factor.name.replace("_", " ").capitalize()
        contributions.append(
            FactorContribution(
                name=factor.name,
                raw_score=round(factor.score, 4),
                weight_share=round(share, 4),
                contribution=round(contrib, 4),
                status=status,
                evidence=note,
            )
        )
        detail = f"{label} ({factor.score:.0%})" + (f": {note}" if note else "")
        if factor.blocker:
            blockers.append(detail)
        elif factor.score >= 0.78:
            strengths.append(detail)
        elif factor.score < 0.55:
            concerns.append(detail)

    contributions.sort(key=lambda c: (-c.contribution, c.name))
    overall = round(max(0.0, min(1.0, overall)), 4)
    tier = _classify_tier(overall, bool(blockers))

    top_drivers = ", ".join(c.name.replace("_", " ") for c in contributions[:2])
    if blockers:
        summary = (
            f"Overall score is {overall:.1%}, but flagged as weak due to {len(blockers)} "
            f"hard blocker(s). Primary scored drivers: {top_drivers}."
        )
    else:
        summary = (
            f"Overall alignment is {overall:.1%} ({tier.value.replace('_', ' ')}), "
            f"driven primarily by {top_drivers}."
        )

    return MatchExplanation(
        candidate_id=candidate_id,
        role_id=role_id,
        overall_score=overall,
        tier=tier,
        contributions=tuple(contributions),
        strengths=tuple(strengths),
        concerns=tuple(concerns),
        blockers=tuple(blockers),
        summary=summary,
    )
