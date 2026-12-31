"""Take-home assignment rubric checking and submission quality scoring."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class AssessmentVerdict(str, Enum):
    """Final outcome for a reviewed take-home submission."""

    PASS = "pass"
    BORDERLINE = "borderline"
    FAIL = "fail"


@dataclass(frozen=True)
class CriterionSpec:
    """Rubric criterion definition for a take-home assignment."""

    key: str
    weight: float
    min_required_score: float = 2.0  # 1..5 scale
    mandatory: bool = False

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError(f"Criterion '{self.key}' weight must be positive.")


DEFAULT_TAKE_HOME_CRITERIA: tuple[CriterionSpec, ...] = (
    CriterionSpec("correctness", weight=0.30, min_required_score=3.0, mandatory=True),
    CriterionSpec("code_quality", weight=0.20, min_required_score=2.5),
    CriterionSpec("testing", weight=0.20, min_required_score=2.5),
    CriterionSpec("documentation", weight=0.15, min_required_score=2.0),
    CriterionSpec("architecture", weight=0.15, min_required_score=2.5),
)


@dataclass(frozen=True)
class TakeHomeSubmission:
    """Reviewed metadata and scores for one candidate take-home project."""

    candidate_id: str
    assignment_id: str
    scores: dict[str, float]
    has_readme: bool = True
    has_tests: bool = True
    runs_cleanly: bool = True
    hours_spent: float = 3.0
    max_recommended_hours: float = 4.0
    reviewer_notes: str = ""


@dataclass(frozen=True)
class AssessmentResult:
    """Structured rubric evaluation outcome for a take-home submission."""

    candidate_id: str
    assignment_id: str
    weighted_score: float
    adjusted_score: float
    verdict: AssessmentVerdict
    missing_criteria: tuple[str, ...]
    failed_mandatory: tuple[str, ...]
    flags: tuple[str, ...]
    summary: str


def evaluate_take_home(
    submission: TakeHomeSubmission,
    criteria: Sequence[CriterionSpec] = DEFAULT_TAKE_HOME_CRITERIA,
    pass_threshold: float = 3.4,
    borderline_threshold: float = 2.8,
) -> AssessmentResult:
    """Score a take-home submission against weighted rubric criteria and hygiene checks."""
    if not criteria:
        raise ValueError("At least one criterion is required.")

    total_w = sum(c.weight for c in criteria)
    weighted_num = 0.0
    missing: list[str] = []
    failed_mandatory: list[str] = []
    flags: list[str] = []

    norm_scores: Mapping[str, float] = {k.strip().lower(): float(v) for k, v in submission.scores.items()}

    for spec in criteria:
        key = spec.key.strip().lower()
        if key not in norm_scores:
            missing.append(key)
            if spec.mandatory:
                failed_mandatory.append(key)
            continue
        score = max(1.0, min(5.0, norm_scores[key]))
        weighted_num += score * (spec.weight / total_w)
        if spec.mandatory and score < spec.min_required_score:
            failed_mandatory.append(key)
        elif score < spec.min_required_score:
            flags.append(f"Low score on '{key}' ({score:.1f} < {spec.min_required_score:.1f}).")

    penalty = 0.0
    if not submission.runs_cleanly:
        penalty += 0.75
        flags.append("Submission failed to run cleanly out of the box (-0.75).")
    if not submission.has_tests:
        penalty += 0.35
        flags.append("No automated tests detected (-0.35).")
    if not submission.has_readme:
        penalty += 0.25
        flags.append("Missing README or setup instructions (-0.25).")
    if submission.hours_spent > submission.max_recommended_hours * 1.5:
        flags.append(
            f"Candidate reported {submission.hours_spent:.1f}h (above {submission.max_recommended_hours:.1f}h guide); "
            "calibrate expectations fairly."
        )
    if missing:
        flags.append(f"Missing rubric scores for: {', '.join(missing)}.")

    adjusted = max(1.0, weighted_num - penalty)

    if failed_mandatory or not submission.runs_cleanly and adjusted < pass_threshold:
        verdict = AssessmentVerdict.FAIL
    elif adjusted >= pass_threshold:
        verdict = AssessmentVerdict.PASS
    elif adjusted >= borderline_threshold:
        verdict = AssessmentVerdict.BORDERLINE
    else:
        verdict = AssessmentVerdict.FAIL

    summary = (
        f"Take-home '{submission.assignment_id}' for {submission.candidate_id}: "
        f"{verdict.value.upper()} (raw={weighted_num:.2f}/5, adjusted={adjusted:.2f}/5)."
    )

    return AssessmentResult(
        candidate_id=submission.candidate_id,
        assignment_id=submission.assignment_id,
        weighted_score=round(weighted_num, 3),
        adjusted_score=round(adjusted, 3),
        verdict=verdict,
        missing_criteria=tuple(missing),
        failed_mandatory=tuple(failed_mandatory),
        flags=tuple(flags),
        summary=summary,
    )
