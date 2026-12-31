"""Interview loop time-budget planning and competency coverage checker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .base import InterviewStage


@dataclass(frozen=True)
class LoopStagePlan:
    """Single scheduled stage inside a candidate's hiring loop."""

    stage: InterviewStage
    duration_minutes: int
    competencies: tuple[str, ...]
    interviewer_count: int = 1
    break_after_minutes: int = 0

    def __post_init__(self) -> None:
        if self.duration_minutes <= 0:
            raise ValueError(f"Stage '{self.stage.value}' duration must be positive.")
        if self.interviewer_count <= 0:
            raise ValueError(f"Stage '{self.stage.value}' interviewer_count must be positive.")
        if self.break_after_minutes < 0:
            raise ValueError("break_after_minutes cannot be negative.")


@dataclass(frozen=True)
class LoopAudit:
    """Validation report for a planned multi-stage interview loop."""

    total_interview_minutes: int
    total_break_minutes: int
    total_elapsed_minutes: int
    total_interviewer_minutes: int
    covered_competencies: tuple[str, ...]
    missing_competencies: tuple[str, ...]
    overloaded_competencies: tuple[str, ...]
    within_budget: bool
    warnings: tuple[str, ...]


def plan_loop_breaks(
    stages: Sequence[LoopStagePlan],
    break_minutes: int = 10,
    long_break_after_minutes: int = 120,
    long_break_minutes: int = 30,
) -> tuple[LoopStagePlan, ...]:
    """Attach candidate-friendly transition breaks between consecutive stages."""
    if not stages:
        return ()
    planned: list[LoopStagePlan] = []
    continuous = 0
    for idx, stage in enumerate(stages):
        continuous += stage.duration_minutes
        if idx == len(stages) - 1:
            brk = 0
        elif continuous >= long_break_after_minutes:
            brk = long_break_minutes
            continuous = 0
        else:
            brk = break_minutes
        planned.append(
            LoopStagePlan(
                stage=stage.stage,
                duration_minutes=stage.duration_minutes,
                competencies=stage.competencies,
                interviewer_count=stage.interviewer_count,
                break_after_minutes=brk,
            )
        )
    return tuple(planned)


def audit_interview_loop(
    stages: Sequence[LoopStagePlan],
    required_competencies: Sequence[str],
    max_elapsed_minutes: int = 240,
    max_stage_minutes: int = 75,
    max_competency_repeats: int = 2,
) -> LoopAudit:
    """Check time budget, panel cost, fatigue limits, and competency coverage."""
    interview_mins = sum(s.duration_minutes for s in stages)
    break_mins = sum(s.break_after_minutes for s in stages)
    elapsed_mins = interview_mins + break_mins
    interviewer_mins = sum(s.duration_minutes * s.interviewer_count for s in stages)

    counts: dict[str, int] = {}
    warnings: list[str] = []

    for s in stages:
        if s.duration_minutes > max_stage_minutes:
            warnings.append(
                f"Stage '{s.stage.value}' ({s.duration_minutes}m) exceeds {max_stage_minutes}m cap."
            )
        if not s.competencies:
            warnings.append(f"Stage '{s.stage.value}' has no assigned competencies.")
        for comp in s.competencies:
            key = comp.strip().lower()
            counts[key] = counts.get(key, 0) + 1

    req_norm = [c.strip().lower() for c in required_competencies if c.strip()]
    missing = tuple(c for c in req_norm if c not in counts)
    overloaded = tuple(sorted(c for c, cnt in counts.items() if cnt > max_competency_repeats))

    if elapsed_mins > max_elapsed_minutes:
        warnings.append(
            f"Total loop elapsed time ({elapsed_mins}m) exceeds {max_elapsed_minutes}m budget."
        )
    if missing:
        warnings.append(f"Missing coverage for competencies: {', '.join(missing)}.")
    if overloaded:
        warnings.append(
            f"Competencies repeated more than {max_competency_repeats}x: {', '.join(overloaded)}."
        )

    return LoopAudit(
        total_interview_minutes=interview_mins,
        total_break_minutes=break_mins,
        total_elapsed_minutes=elapsed_mins,
        total_interviewer_minutes=interviewer_mins,
        covered_competencies=tuple(sorted(counts)),
        missing_competencies=missing,
        overloaded_competencies=overloaded,
        within_budget=elapsed_mins <= max_elapsed_minutes,
        warnings=tuple(warnings),
    )


def scale_stage_durations(
    stages: Sequence[LoopStagePlan],
    target_interview_minutes: int,
    min_stage_minutes: int = 15,
) -> tuple[LoopStagePlan, ...]:
    """Proportionally resize stage durations to fit a target interview-only budget."""
    if not stages or target_interview_minutes <= 0:
        return ()
    current = sum(s.duration_minutes for s in stages)
    ratio = target_interview_minutes / max(current, 1)
    scaled = [
        LoopStagePlan(
            stage=s.stage,
            duration_minutes=max(min_stage_minutes, int(round((s.duration_minutes * ratio) / 5.0) * 5)),
            competencies=s.competencies,
            interviewer_count=s.interviewer_count,
            break_after_minutes=s.break_after_minutes,
        )
        for s in stages
    ]
    return tuple(scaled)
