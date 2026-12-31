"""Weighted rubric scoring engine for candidate-to-role evaluation.

Supports linear, concave (diminishing returns), and convex (excellence-rewarding)
score curves, missing-value policies, required-dimension floors, and full audit
trails for every weighted contribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping, Sequence


class MissingPolicy(str, Enum):
    """Strategy when a candidate lacks a score for a rubric dimension."""

    ZERO = "zero"
    NEUTRAL = "neutral"
    RENORMALIZE = "renormalize"


class CurveType(str, Enum):
    """Monotonic transformation curve applied to raw [0, 1] dimension scores."""

    LINEAR = "linear"
    CONCAVE = "concave"
    CONVEX = "convex"
    STEP = "step"


@dataclass(frozen=True)
class RubricDimension:
    """Definition of one weighted evaluation criterion."""

    name: str
    weight: float
    min_score: float = 0.0
    max_score: float = 1.0
    required_floor: float | None = None
    missing_policy: MissingPolicy = MissingPolicy.ZERO
    curve: CurveType = CurveType.LINEAR
    step_threshold: float = 0.7
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Dimension name must be non-empty")
        if self.weight < 0.0:
            raise ValueError(f"Dimension '{self.name}' weight must be >= 0")
        if self.max_score <= self.min_score:
            raise ValueError(f"Dimension '{self.name}' max_score must exceed min_score")
        if not 0.0 <= self.step_threshold <= 1.0:
            raise ValueError(f"Dimension '{self.name}' step_threshold must be in [0, 1]")


@dataclass(frozen=True)
class DimensionBreakdown:
    """Auditable evaluation result for a single rubric dimension."""

    name: str
    raw_value: float | None
    normalized_score: float
    curved_score: float
    effective_weight: float
    weighted_contribution: float
    missing: bool
    passed_floor: bool


@dataclass(frozen=True)
class RubricResult:
    """Complete rubric score and diagnostic metadata for a candidate."""

    candidate_id: str
    total_score: float
    percentage: float
    band: str
    passed_all_floors: bool
    failed_floors: tuple[str, ...]
    missing_dimensions: tuple[str, ...]
    breakdowns: tuple[DimensionBreakdown, ...]


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _apply_curve(score: float, curve: CurveType, step_threshold: float) -> float:
    clamped = _clamp(score)
    if curve == CurveType.LINEAR:
        return clamped
    if curve == CurveType.CONCAVE:
        return math.sqrt(clamped)
    if curve == CurveType.CONVEX:
        return clamped * clamped
    if curve == CurveType.STEP:
        return 1.0 if clamped >= step_threshold else 0.0
    raise ValueError(f"Unsupported curve type: {curve}")


def _assign_band(score: float, bands: Sequence[tuple[float, str]]) -> str:
    for threshold, label in bands:
        if score >= threshold:
            return label
    return bands[-1][1] if bands else "unrated"


DEFAULT_BANDS: tuple[tuple[float, str], ...] = (
    (0.85, "strong_match"),
    (0.70, "good_match"),
    (0.55, "partial_match"),
    (0.40, "weak_match"),
    (0.00, "no_match"),
)


class RubricScorer:
    """Evaluates candidates against a weighted set of rubric dimensions."""

    def __init__(
        self,
        dimensions: Sequence[RubricDimension],
        bands: Sequence[tuple[float, str]] = DEFAULT_BANDS,
        floor_cap: float | None = 0.49,
    ) -> None:
        if not dimensions:
            raise ValueError("RubricScorer requires at least one dimension")
        names = [d.name for d in dimensions]
        if len(set(names)) != len(names):
            raise ValueError("Rubric dimension names must be unique")
        if sum(d.weight for d in dimensions) <= 0.0:
            raise ValueError("Total rubric weight must be > 0")
        self._dimensions = tuple(dimensions)
        self._bands = tuple(sorted(bands, key=lambda b: b[0], reverse=True))
        self._floor_cap = floor_cap

    @property
    def dimensions(self) -> tuple[RubricDimension, ...]:
        """Return configured rubric dimensions."""
        return self._dimensions

    def score_candidate(
        self,
        candidate_id: str,
        raw_scores: Mapping[str, float | None],
    ) -> RubricResult:
        """Compute weighted rubric score and dimension breakdown for one candidate."""
        active_weight = 0.0
        for dim in self._dimensions:
            val = raw_scores.get(dim.name)
            if val is None and dim.missing_policy == MissingPolicy.RENORMALIZE:
                continue
            active_weight += dim.weight

        if active_weight <= 0.0:
            breakdowns = tuple(
                DimensionBreakdown(
                    name=d.name,
                    raw_value=None,
                    normalized_score=0.0,
                    curved_score=0.0,
                    effective_weight=0.0,
                    weighted_contribution=0.0,
                    missing=True,
                    passed_floor=d.required_floor is None,
                )
                for d in self._dimensions
            )
            failed = tuple(d.name for d in self._dimensions if d.required_floor is not None)
            missing = tuple(d.name for d in self._dimensions)
            return RubricResult(
                candidate_id=candidate_id,
                total_score=0.0,
                percentage=0.0,
                band=_assign_band(0.0, self._bands),
                passed_all_floors=not failed,
                failed_floors=failed,
                missing_dimensions=missing,
                breakdowns=breakdowns,
            )

        breakdowns_list: list[DimensionBreakdown] = []
        failed_floors: list[str] = []
        missing_dims: list[str] = []
        total = 0.0

        for dim in self._dimensions:
            raw_val = raw_scores.get(dim.name)
            is_missing = raw_val is None
            if is_missing:
                missing_dims.append(dim.name)
                if dim.missing_policy == MissingPolicy.RENORMALIZE:
                    norm = 0.0
                    curved = 0.0
                    eff_weight = 0.0
                elif dim.missing_policy == MissingPolicy.NEUTRAL:
                    norm = 0.5
                    curved = _apply_curve(norm, dim.curve, dim.step_threshold)
                    eff_weight = dim.weight / active_weight
                else:
                    norm = 0.0
                    curved = 0.0
                    eff_weight = dim.weight / active_weight
            else:
                norm = _clamp((float(raw_val) - dim.min_score) / (dim.max_score - dim.min_score))
                curved = _apply_curve(norm, dim.curve, dim.step_threshold)
                eff_weight = dim.weight / active_weight

            passed_floor = True
            if dim.required_floor is not None:
                floor_norm = _clamp(
                    (dim.required_floor - dim.min_score) / (dim.max_score - dim.min_score)
                )
                passed_floor = (not is_missing) and (norm >= floor_norm)
                if not passed_floor:
                    failed_floors.append(dim.name)

            contribution = eff_weight * curved
            total += contribution
            breakdowns_list.append(
                DimensionBreakdown(
                    name=dim.name,
                    raw_value=None if raw_val is None else float(raw_val),
                    normalized_score=round(norm, 6),
                    curved_score=round(curved, 6),
                    effective_weight=round(eff_weight, 6),
                    weighted_contribution=round(contribution, 6),
                    missing=is_missing,
                    passed_floor=passed_floor,
                )
            )

        if failed_floors and self._floor_cap is not None:
            total = min(total, self._floor_cap)
        total = round(_clamp(total), 6)

        return RubricResult(
            candidate_id=candidate_id,
            total_score=total,
            percentage=round(total * 100.0, 2),
            band=_assign_band(total, self._bands),
            passed_all_floors=not failed_floors,
            failed_floors=tuple(failed_floors),
            missing_dimensions=tuple(missing_dims),
            breakdowns=tuple(breakdowns_list),
        )

    def rank_candidates(
        self,
        candidates: Mapping[str, Mapping[str, float | None]],
    ) -> list[RubricResult]:
        """Score and rank candidates by floor status, score descending, then ID."""
        results = [self.score_candidate(cid, scores) for cid, scores in candidates.items()]
        results.sort(key=lambda r: (not r.passed_all_floors, -r.total_score, r.candidate_id))
        return results
