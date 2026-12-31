"""Skill-gap analysis and transferable-skill upskilling recommendations.

Compares a candidate's verified skills against job requirements, awarding
partial credit for adjacent transferable skills and estimating ramp-up effort
for missing competencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence


class SkillPriority(str, Enum):
    """Relative importance of a required skill in the target role."""

    CRITICAL = "critical"
    IMPORTANT = "important"
    NICE_TO_HAVE = "nice_to_have"


_PRIORITY_WEIGHTS: dict[SkillPriority, float] = {
    SkillPriority.CRITICAL: 3.0,
    SkillPriority.IMPORTANT: 2.0,
    SkillPriority.NICE_TO_HAVE: 1.0,
}

DEFAULT_ALIASES: dict[str, str] = {
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "psql": "postgresql",
    "ts": "typescript",
    "js": "javascript",
    "py": "python",
    "golang": "go",
    "tf": "terraform",
    "gcp": "google cloud",
    "aws": "amazon web services",
    "sklearn": "scikit-learn",
    "ci/cd": "cicd",
    "reactjs": "react",
    "nodejs": "node.js",
}

DEFAULT_ADJACENCY: dict[str, dict[str, float]] = {
    "kubernetes": {"docker": 0.55, "helm": 0.65, "ecs": 0.50},
    "postgresql": {"mysql": 0.70, "sqlite": 0.55, "oracle": 0.60, "sql": 0.50},
    "typescript": {"javascript": 0.75, "flow": 0.60},
    "react": {"vue": 0.60, "angular": 0.50, "svelte": 0.60},
    "terraform": {"pulumi": 0.75, "cloudformation": 0.65, "ansible": 0.45},
    "google cloud": {"amazon web services": 0.65, "azure": 0.60},
    "amazon web services": {"google cloud": 0.65, "azure": 0.65},
    "pytorch": {"tensorflow": 0.70, "jax": 0.65},
    "tensorflow": {"pytorch": 0.70, "keras": 0.80},
    "kafka": {"rabbitmq": 0.60, "sqs": 0.50, "pulsar": 0.70},
    "fastapi": {"flask": 0.70, "django": 0.60, "starlette": 0.80},
    "graphql": {"rest": 0.50, "grpc": 0.55},
}

DEFAULT_BASE_RAMP_WEEKS: dict[SkillPriority, float] = {
    SkillPriority.CRITICAL: 6.0,
    SkillPriority.IMPORTANT: 4.0,
    SkillPriority.NICE_TO_HAVE: 2.0,
}


def normalize_skill(name: str, aliases: Mapping[str, str] = DEFAULT_ALIASES) -> str:
    """Lowercase, trim, and resolve known aliases for a skill name."""
    cleaned = " ".join(name.strip().lower().split())
    return aliases.get(cleaned, cleaned)


@dataclass(frozen=True)
class SkillRequirement:
    """Target skill expectation for a role."""

    name: str
    priority: SkillPriority = SkillPriority.IMPORTANT
    min_proficiency: float = 0.7  # 0.0 to 1.0 scale
    ramp_weeks_if_missing: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_proficiency <= 1.0:
            raise ValueError(f"min_proficiency for '{self.name}' must be in [0, 1]")


@dataclass(frozen=True)
class SkillGapItem:
    """Detailed gap assessment and upskill suggestion for one missing/weak skill."""

    skill: str
    priority: SkillPriority
    gap_size: float
    candidate_proficiency: float
    transferable_from: str | None
    transfer_credit: float
    estimated_ramp_weeks: float
    recommendation: str


@dataclass(frozen=True)
class SkillGapReport:
    """Complete skill coverage and upskilling plan for a candidate-role pair."""

    coverage_score: float
    exact_matches: tuple[str, ...]
    partial_matches: tuple[str, ...]
    missing_critical: tuple[str, ...]
    gaps: tuple[SkillGapItem, ...]
    total_estimated_ramp_weeks: float
    strengths_summary: str


def _build_recommendation(
    skill: str,
    priority: SkillPriority,
    transfer_source: str | None,
    ramp_weeks: float,
) -> str:
    urgency = {
        SkillPriority.CRITICAL: "Prioritize before start date",
        SkillPriority.IMPORTANT: "Target during first 30-60 days",
        SkillPriority.NICE_TO_HAVE: "Optional stretch goal",
    }[priority]
    if transfer_source:
        return (
            f"{urgency}: bridge from existing '{transfer_source}' experience "
            f"to '{skill}' (~{ramp_weeks:.1f} weeks focused practice)."
        )
    return (
        f"{urgency}: complete structured fundamentals and a scoped project "
        f"in '{skill}' (~{ramp_weeks:.1f} weeks)."
    )


def analyze_skill_gaps(
    candidate_skills: Mapping[str, float] | Sequence[str],
    requirements: Sequence[SkillRequirement],
    aliases: Mapping[str, str] = DEFAULT_ALIASES,
    adjacency: Mapping[str, Mapping[str, float]] = DEFAULT_ADJACENCY,
) -> SkillGapReport:
    """Analyze skill gaps and generate prioritized upskill recommendations.

    ``candidate_skills`` may be a mapping of ``skill -> proficiency (0..1)`` or
    a plain sequence of skill names (assumed proficiency ``0.85``).
    """
    if not requirements:
        return SkillGapReport(
            coverage_score=1.0,
            exact_matches=(),
            partial_matches=(),
            missing_critical=(),
            gaps=(),
            total_estimated_ramp_weeks=0.0,
            strengths_summary="No skill requirements configured.",
        )

    prof_map: dict[str, float] = {}
    if isinstance(candidate_skills, Mapping):
        for name, level in candidate_skills.items():
            canon = normalize_skill(name, aliases)
            prof_map[canon] = max(prof_map.get(canon, 0.0), max(0.0, min(1.0, float(level))))
    else:
        for name in candidate_skills:
            canon = normalize_skill(name, aliases)
            prof_map[canon] = max(prof_map.get(canon, 0.0), 0.85)

    exact: list[str] = []
    partial: list[str] = []
    missing_critical: list[str] = []
    gaps: list[SkillGapItem] = []

    weighted_credit = 0.0
    total_weight = 0.0

    for req in requirements:
        canon_req = normalize_skill(req.name, aliases)
        weight = _PRIORITY_WEIGHTS[req.priority]
        total_weight += weight
        direct = prof_map.get(canon_req, 0.0)

        best_source: str | None = None
        best_transfer = 0.0
        for adj_skill, factor in adjacency.get(canon_req, {}).items():
            canon_adj = normalize_skill(adj_skill, aliases)
            if canon_adj in prof_map:
                credit = prof_map[canon_adj] * factor
                if credit > best_transfer:
                    best_transfer = credit
                    best_source = canon_adj

        effective = max(direct, best_transfer)
        coverage_ratio = min(1.0, effective / req.min_proficiency) if req.min_proficiency > 0 else 1.0
        weighted_credit += weight * coverage_ratio

        if direct >= req.min_proficiency:
            exact.append(canon_req)
            continue

        gap_size = round(max(0.0, req.min_proficiency - direct), 4)
        base_weeks = (
            req.ramp_weeks_if_missing
            if req.ramp_weeks_if_missing is not None
            else DEFAULT_BASE_RAMP_WEEKS[req.priority]
        )
        discount = min(0.65, best_transfer * 0.75)
        ramp_weeks = round(max(0.5, base_weeks * (gap_size / max(req.min_proficiency, 0.1)) * (1.0 - discount)), 1)

        if effective >= req.min_proficiency * 0.45:
            partial.append(canon_req)
        elif req.priority == SkillPriority.CRITICAL:
            missing_critical.append(canon_req)

        gaps.append(
            SkillGapItem(
                skill=canon_req,
                priority=req.priority,
                gap_size=gap_size,
                candidate_proficiency=round(direct, 3),
                transferable_from=best_source if best_transfer > direct else None,
                transfer_credit=round(best_transfer, 3),
                estimated_ramp_weeks=ramp_weeks,
                recommendation=_build_recommendation(
                    canon_req, req.priority, best_source if best_transfer > direct else None, ramp_weeks
                ),
            )
        )

    gaps.sort(key=lambda g: (-_PRIORITY_WEIGHTS[g.priority], -g.gap_size, g.skill))
    coverage = round(weighted_credit / total_weight, 6) if total_weight > 0 else 1.0
    total_ramp = round(sum(g.estimated_ramp_weeks for g in gaps), 1)
    summary = (
        f"Matched {len(exact)}/{len(requirements)} skills directly"
        + (f", {len(partial)} partially covered via adjacent skills." if partial else ".")
    )

    return SkillGapReport(
        coverage_score=coverage,
        exact_matches=tuple(exact),
        partial_matches=tuple(partial),
        missing_critical=tuple(missing_critical),
        gaps=tuple(gaps),
        total_estimated_ramp_weeks=total_ramp,
        strengths_summary=summary,
    )
