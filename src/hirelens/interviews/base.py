"""Core immutable interfaces and domain types for the interviews package."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, Sequence


class InterviewStage(str, Enum):
    """Canonical stages inside a structured hiring loop."""

    RECRUITER_SCREEN = "recruiter_screen"
    TECHNICAL_SCREEN = "technical_screen"
    SYSTEM_DESIGN = "system_design"
    CODING = "coding"
    BEHAVIORAL = "behavioral"
    HIRING_MANAGER = "hiring_manager"
    TAKE_HOME_REVIEW = "take_home_review"
    FINAL_DEBRIEF = "final_debrief"


class DifficultyLevel(str, Enum):
    """Relative difficulty / seniority calibration for interview prompts."""

    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"


class HireSignal(str, Enum):
    """Normalized interviewer hiring recommendation."""

    STRONG_NO = "strong_no"
    NO_HIRE = "no_hire"
    LEAN_NO = "lean_no"
    LEAN_YES = "lean_yes"
    HIRE = "hire"
    STRONG_HIRE = "strong_hire"

    @property
    def numeric_value(self) -> float:
        return {
            HireSignal.STRONG_NO: 1.0,
            HireSignal.NO_HIRE: 2.0,
            HireSignal.LEAN_NO: 2.5,
            HireSignal.LEAN_YES: 3.5,
            HireSignal.HIRE: 4.0,
            HireSignal.STRONG_HIRE: 5.0,
        }[self]


@dataclass(frozen=True)
class Competency:
    """Evaluated dimension in an interview rubric or hiring loop."""

    key: str
    name: str
    description: str
    weight: float = 1.0
    required: bool = True

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("Competency key must be non-empty.")
        if self.weight < 0.0:
            raise ValueError(f"Competency '{self.key}' weight must be non-negative.")


@dataclass(frozen=True)
class InterviewQuestion:
    """Structured prompt tied to a competency, stage, and difficulty level."""

    question_id: str
    prompt: str
    competency: str
    stage: InterviewStage
    difficulty: DifficultyLevel
    duration_minutes: int = 10
    tags: tuple[str, ...] = ()
    follow_ups: tuple[str, ...] = ()
    expected_signals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.duration_minutes <= 0:
            raise ValueError(f"Question '{self.question_id}' duration must be positive.")


@dataclass(frozen=True)
class RubricLevel:
    """Behavioral anchor describing a single integer score on a rubric."""

    score: int
    label: str
    criteria: tuple[str, ...]


@dataclass(frozen=True)
class ScoringRubric:
    """Anchored scoring scale for evaluating one competency."""

    competency: str
    levels: tuple[RubricLevel, ...]
    version: str = "1.0"

    def level_for(self, score: int) -> RubricLevel | None:
        for level in self.levels:
            if level.score == score:
                return level
        return None


@dataclass(frozen=True)
class InterviewFeedback:
    """Structured feedback record submitted by a single interviewer."""

    interviewer_id: str
    candidate_id: str
    stage: InterviewStage
    signal: HireSignal
    competency_scores: dict[str, int] = field(default_factory=dict)
    strengths: tuple[str, ...] = ()
    concerns: tuple[str, ...] = ()
    notes: str = ""
    confidence: float = 0.8

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0.0, 1.0].")
        for comp, val in self.competency_scores.items():
            if not 1 <= val <= 5:
                raise ValueError(f"Score for '{comp}' must be between 1 and 5.")


@dataclass(frozen=True)
class InterviewGuide:
    """Ordered interview plan prepared for a specific role and stage."""

    role_title: str
    stage: InterviewStage
    duration_minutes: int
    questions: tuple[InterviewQuestion, ...]
    focus_competencies: tuple[str, ...]
    opening_note: str = ""
    closing_note: str = ""

    @property
    def planned_minutes(self) -> int:
        return sum(q.duration_minutes for q in self.questions)


class ScoreEvaluator(Protocol):
    """Protocol implemented by evaluators that turn feedback into scores."""

    def evaluate(self, records: Sequence[InterviewFeedback]) -> float:
        """Compute an aggregate normalized score from feedback records."""
        ...
