"""Anchored 1-5 scoring rubric template registry for structured interviews."""

from __future__ import annotations

from typing import Iterable

from .base import RubricLevel, ScoringRubric


def _standard_levels(
    s1: tuple[str, ...],
    s2: tuple[str, ...],
    s3: tuple[str, ...],
    s4: tuple[str, ...],
    s5: tuple[str, ...],
) -> tuple[RubricLevel, ...]:
    return (
        RubricLevel(1, "Strong No", s1),
        RubricLevel(2, "Below Bar", s2),
        RubricLevel(3, "Meets Bar", s3),
        RubricLevel(4, "Strong", s4),
        RubricLevel(5, "Exceptional", s5),
    )


DEFAULT_RUBRICS: tuple[ScoringRubric, ...] = (
    ScoringRubric(
        competency="system_design",
        levels=_standard_levels(
            ("Misses core requirements", "Cannot outline basic components"),
            ("Happy-path sketch only", "Ignores failure modes and scale"),
            ("Covers functional requirements", "Identifies primary bottlenecks and storage"),
            ("Balances trade-offs explicitly", "Addresses reliability, retries, and observability"),
            ("Anticipates organizational and evolution risks", "Quantifies SLIs, cost, and rollout"),
        ),
    ),
    ScoringRubric(
        competency="coding_fundamentals",
        levels=_standard_levels(
            ("Unable to produce working logic", "Major syntax or conceptual gaps"),
            ("Partial solution needing heavy hints", "Misses obvious edge cases"),
            ("Correct, readable solution", "Explains time/space complexity accurately"),
            ("Clean modular code with tests", "Handles edge cases proactively"),
            ("Production-grade design and invariants", "Identifies subtle concurrency/memory risks"),
        ),
    ),
    ScoringRubric(
        competency="data_modeling",
        levels=_standard_levels(
            ("Cannot design normalized entities", "Misunderstands basic queries"),
            ("Works for trivial datasets", "Overlooks indexing or migration safety"),
            ("Appropriate schema and indexes", "Considers basic query access patterns"),
            ("Clear zero-downtime migration plan", "Reasons about cardinality and write amplification"),
            ("Architects multi-region/high-volume lifecycle", "Balances consistency, archival, and cost"),
        ),
    ),
    ScoringRubric(
        competency="incident_response",
        levels=_standard_levels(
            ("Panics or blames others", "No structured troubleshooting"),
            ("Reacts ad hoc without hypotheses", "Skips stakeholder communication"),
            ("Uses metrics/logs to isolate root cause", "Provides post-incident follow-ups"),
            ("Coordinates calmly across teams", "Turns incidents into durable guardrails"),
            ("Elevates org-wide resilience", "Designs automated detection and game-days"),
        ),
    ),
    ScoringRubric(
        competency="collaboration",
        levels=_standard_levels(
            ("Dismissive of feedback", "Unwilling to consider alternatives"),
            ("Defends stance without evidence", "Limited cross-team context"),
            ("Communicates clearly and respectfully", "Commits after decisions are made"),
            ("Unblocks peers with structured alignment", "Adapts style for diverse audiences"),
            ("Raises team cohesion on ambiguous initiatives", "Coaches others through conflict"),
        ),
    ),
)


class RubricRegistry:
    """In-memory catalog of versioned competency scoring rubrics."""

    def __init__(self, rubrics: Iterable[ScoringRubric] | None = None) -> None:
        self._rubrics: dict[str, ScoringRubric] = {}
        seed = DEFAULT_RUBRICS if rubrics is None else tuple(rubrics)
        for rubric in seed:
            self.register(rubric)

    def register(self, rubric: ScoringRubric) -> None:
        """Validate and register a rubric template."""
        self.validate(rubric)
        self._rubrics[rubric.competency.strip().lower()] = rubric

    def get(self, competency: str) -> ScoringRubric | None:
        return self._rubrics.get(competency.strip().lower())

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._rubrics))

    def describe_score(self, competency: str, score: int) -> str:
        """Return a concise rubric anchor description for a competency score."""
        rubric = self.get(competency)
        if rubric is None:
            return f"{competency}: {score}/5 (custom competency)"
        level = rubric.level_for(score)
        if level is None:
            raise ValueError(f"Score {score} not defined in rubric '{competency}'.")
        return f"{competency} {score}/5 ({level.label}): {'; '.join(level.criteria)}"

    def build_fallback_rubric(self, competency: str) -> ScoringRubric:
        """Generate a generic anchored 1-5 rubric for custom competencies."""
        clean = competency.strip().lower()
        return ScoringRubric(
            competency=clean,
            levels=_standard_levels(
                (f"No evidence of {clean}",),
                (f"Inconsistent or weak demonstration of {clean}",),
                (f"Reliable baseline execution of {clean}",),
                (f"Strong independent execution of {clean}",),
                (f"Role-model mastery and multiplier impact in {clean}",),
            ),
            version="fallback-1.0",
        )

    @staticmethod
    def validate(rubric: ScoringRubric) -> None:
        """Ensure a rubric defines unique integer scores covering 1 through 5."""
        scores = [level.score for level in rubric.levels]
        if len(scores) != len(set(scores)):
            raise ValueError(f"Rubric '{rubric.competency}' contains duplicate scores.")
        if set(scores) != {1, 2, 3, 4, 5}:
            raise ValueError(
                f"Rubric '{rubric.competency}' must define exact levels 1..5, got {sorted(scores)}."
            )
        for level in rubric.levels:
            if not level.criteria:
                raise ValueError(
                    f"Rubric '{rubric.competency}' level {level.score} requires criteria."
                )
