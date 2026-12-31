"""API request/response schemas with Pydantic models and dataclass fallbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

try:
    from pydantic import BaseModel, ConfigDict, Field  # type: ignore

    PYDANTIC_AVAILABLE = True
except ImportError:
    BaseModel = None  # type: ignore[assignment,misc]
    ConfigDict = None  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment,misc]
    PYDANTIC_AVAILABLE = False


class PipelineStage(str, Enum):
    """Canonical hiring pipeline stages."""

    APPLIED = "applied"
    SCREENING = "screening"
    TECHNICAL = "technical"
    ONSITE = "onsite"
    OFFER = "offer"
    HIRED = "hired"
    REJECTED = "rejected"


class Recommendation(str, Enum):
    """Structured interview recommendation levels."""

    STRONG_NO = "strong_no"
    NO = "no"
    YES = "yes"
    STRONG_YES = "strong_yes"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


def _validate_unit_interval(value: float, field_name: str) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")
    return value


class _SchemaBaseMixin:
    """Shared serialization helper for dataclass fallback schemas."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def model_dump(self) -> Dict[str, Any]:
        return self.to_dict()


if PYDANTIC_AVAILABLE:

    class _HireLensModel(BaseModel):  # type: ignore[valid-type,misc]
        model_config = ConfigDict(extra="forbid", populate_by_name=True)

        def to_dict(self) -> Dict[str, Any]:
            return self.model_dump()

    class ErrorResponse(_HireLensModel):
        error: str
        detail: str
        request_id: Optional[str] = None

    class HealthResponse(_HireLensModel):
        status: str = "ok"
        service: str = "hirelens"
        version: str = "0.1.0"
        timestamp: str = Field(default_factory=_utc_now_iso)

    class CandidateCreate(_HireLensModel):
        candidate_id: str = Field(min_length=1)
        full_name: str = Field(min_length=1)
        email: str = Field(min_length=3)
        job_id: str = Field(min_length=1)
        stage: PipelineStage = PipelineStage.APPLIED
        skills: List[str] = Field(default_factory=list)
        years_experience: float = Field(default=0.0, ge=0.0)
        resume_text: str = ""
        metadata: Dict[str, Any] = Field(default_factory=dict)

    class CandidateUpdate(_HireLensModel):
        stage: Optional[PipelineStage] = None
        skills: Optional[List[str]] = None
        years_experience: Optional[float] = Field(default=None, ge=0.0)
        metadata: Optional[Dict[str, Any]] = None

    class CandidateResponse(_HireLensModel):
        candidate_id: str
        full_name: str
        email: str
        job_id: str
        stage: PipelineStage
        skills: List[str] = Field(default_factory=list)
        years_experience: float = 0.0
        resume_text: str = ""
        blind_mode: bool = False
        metadata: Dict[str, Any] = Field(default_factory=dict)
        created_at: str = Field(default_factory=_utc_now_iso)

    class ResumeIngestRequest(_HireLensModel):
        candidate_id: str = Field(min_length=1)
        text: str = Field(min_length=1)
        filename: str = "resume.txt"
        anonymize: bool = False
        candidate_names: List[str] = Field(default_factory=list)

    class ResumeIngestResponse(_HireLensModel):
        candidate_id: str
        filename: str
        extracted_skills: List[str] = Field(default_factory=list)
        word_count: int = 0
        anonymized: bool = False
        redaction_counts: Dict[str, int] = Field(default_factory=dict)
        preview_text: str = ""

    class MatchRequest(_HireLensModel):
        job_id: str = Field(min_length=1)
        job_description: str = Field(min_length=1)
        required_skills: List[str] = Field(default_factory=list)
        candidate_ids: Optional[List[str]] = None
        top_k: int = Field(default=10, ge=1, le=200)
        weights: Dict[str, float] = Field(
            default_factory=lambda: {"lexical": 0.45, "skills": 0.55}
        )

    class MatchDimensionScore(_HireLensModel):
        name: str
        score: float = Field(ge=0.0, le=1.0)
        weight: float = Field(ge=0.0)
        contribution: float = Field(ge=0.0)

    class MatchResultItem(_HireLensModel):
        candidate_id: str
        job_id: str
        total_score: float = Field(ge=0.0, le=1.0)
        band: str
        matched_skills: List[str] = Field(default_factory=list)
        missing_skills: List[str] = Field(default_factory=list)
        dimensions: List[MatchDimensionScore] = Field(default_factory=list)
        rank: int = Field(ge=1)

    class MatchResponse(_HireLensModel):
        job_id: str
        total_candidates: int
        results: List[MatchResultItem] = Field(default_factory=list)

    class InterviewCreate(_HireLensModel):
        interview_id: str = Field(min_length=1)
        candidate_id: str = Field(min_length=1)
        job_id: str = Field(min_length=1)
        interviewer_id: str = Field(min_length=1)
        stage: str = "technical"
        scheduled_at: str = Field(default_factory=_utc_now_iso)
        competencies: List[str] = Field(default_factory=list)

    class InterviewResponse(_HireLensModel):
        interview_id: str
        candidate_id: str
        job_id: str
        interviewer_id: str
        stage: str
        scheduled_at: str
        status: str = "scheduled"
        competencies: List[str] = Field(default_factory=list)
        questions: List[str] = Field(default_factory=list)

    class ScorecardCriterion(_HireLensModel):
        competency: str = Field(min_length=1)
        rating: int = Field(ge=1, le=4)
        evidence: str = ""

    class ScorecardSubmit(_HireLensModel):
        scorecard_id: str = Field(min_length=1)
        interview_id: str = Field(min_length=1)
        candidate_id: str = Field(min_length=1)
        interviewer_id: str = Field(min_length=1)
        recommendation: Recommendation
        criteria: List[ScorecardCriterion] = Field(default_factory=list)
        notes: str = ""

    class ScorecardResponse(_HireLensModel):
        scorecard_id: str
        interview_id: str
        candidate_id: str
        interviewer_id: str
        recommendation: Recommendation
        average_rating: float = Field(ge=0.0, le=4.0)
        criteria: List[ScorecardCriterion] = Field(default_factory=list)
        notes: str = ""
        submitted_at: str = Field(default_factory=_utc_now_iso)

    class FairnessOutcomeInput(_HireLensModel):
        candidate_id: str = Field(min_length=1)
        selected: bool
        score: float = Field(ge=0.0, le=1.0)
        attributes: Dict[str, str] = Field(default_factory=dict)
        qualified: Optional[bool] = None

    class FairnessAuditRequest(_HireLensModel):
        job_id: str = Field(min_length=1)
        protected_attributes: List[str] = Field(min_length=1)
        outcomes: List[FairnessOutcomeInput] = Field(min_length=1)
        min_group_size: int = Field(default=5, ge=1)
        ratio_threshold: float = Field(default=0.80, gt=0.0, le=1.0)

    class FairnessAuditResponse(_HireLensModel):
        job_id: str
        overall_status: str
        reports: List[Dict[str, Any]] = Field(default_factory=list)
        summary: Dict[str, Any] = Field(default_factory=dict)
        evaluated_at: str = Field(default_factory=_utc_now_iso)

    class JdLintRequest(_HireLensModel):
        text: str = Field(min_length=1)
        role_title: str = ""

    class JdLintIssue(_HireLensModel):
        term: str
        category: str
        suggestion: str
        severity: str

    class JdLintResponse(_HireLensModel):
        role_title: str
        inclusivity_score: float = Field(ge=0.0, le=100.0)
        issue_count: int
        issues: List[JdLintIssue] = Field(default_factory=list)

    class AuditLogEntryResponse(_HireLensModel):
        entry_id: str
        actor: str
        action: str
        resource: str
        timestamp: str
        entry_hash: str
        prev_hash: str
        metadata: Dict[str, Any] = Field(default_factory=dict)

else:

    @dataclass
    class ErrorResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        error: str
        detail: str
        request_id: Optional[str] = None

    @dataclass
    class HealthResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        status: str = "ok"
        service: str = "hirelens"
        version: str = "0.1.0"
        timestamp: str = field(default_factory=_utc_now_iso)

    @dataclass
    class CandidateCreate(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        full_name: str
        email: str
        job_id: str
        stage: PipelineStage = PipelineStage.APPLIED
        skills: List[str] = field(default_factory=list)
        years_experience: float = 0.0
        resume_text: str = ""
        metadata: Dict[str, Any] = field(default_factory=dict)

        def __post_init__(self) -> None:
            _validate_non_empty(self.candidate_id, "candidate_id")
            _validate_non_empty(self.full_name, "full_name")
            _validate_non_empty(self.email, "email")
            _validate_non_empty(self.job_id, "job_id")
            if self.years_experience < 0:
                raise ValueError("years_experience must be >= 0")

    @dataclass
    class CandidateUpdate(_SchemaBaseMixin):  # type: ignore[no-redef]
        stage: Optional[PipelineStage] = None
        skills: Optional[List[str]] = None
        years_experience: Optional[float] = None
        metadata: Optional[Dict[str, Any]] = None

        def __post_init__(self) -> None:
            if self.years_experience is not None and self.years_experience < 0:
                raise ValueError("years_experience must be >= 0")

    @dataclass
    class CandidateResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        full_name: str
        email: str
        job_id: str
        stage: PipelineStage
        skills: List[str] = field(default_factory=list)
        years_experience: float = 0.0
        resume_text: str = ""
        blind_mode: bool = False
        metadata: Dict[str, Any] = field(default_factory=dict)
        created_at: str = field(default_factory=_utc_now_iso)

    @dataclass
    class ResumeIngestRequest(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        text: str
        filename: str = "resume.txt"
        anonymize: bool = False
        candidate_names: List[str] = field(default_factory=list)

        def __post_init__(self) -> None:
            _validate_non_empty(self.candidate_id, "candidate_id")
            _validate_non_empty(self.text, "text")

    @dataclass
    class ResumeIngestResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        filename: str
        extracted_skills: List[str] = field(default_factory=list)
        word_count: int = 0
        anonymized: bool = False
        redaction_counts: Dict[str, int] = field(default_factory=dict)
        preview_text: str = ""

    @dataclass
    class MatchRequest(_SchemaBaseMixin):  # type: ignore[no-redef]
        job_id: str
        job_description: str
        required_skills: List[str] = field(default_factory=list)
        candidate_ids: Optional[List[str]] = None
        top_k: int = 10
        weights: Dict[str, float] = field(
            default_factory=lambda: {"lexical": 0.45, "skills": 0.55}
        )

        def __post_init__(self) -> None:
            _validate_non_empty(self.job_id, "job_id")
            _validate_non_empty(self.job_description, "job_description")
            if self.top_k < 1:
                raise ValueError("top_k must be >= 1")

    @dataclass
    class MatchDimensionScore(_SchemaBaseMixin):  # type: ignore[no-redef]
        name: str
        score: float
        weight: float
        contribution: float

        def __post_init__(self) -> None:
            _validate_unit_interval(self.score, "score")

    @dataclass
    class MatchResultItem(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        job_id: str
        total_score: float
        band: str
        matched_skills: List[str] = field(default_factory=list)
        missing_skills: List[str] = field(default_factory=list)
        dimensions: List[MatchDimensionScore] = field(default_factory=list)
        rank: int = 1

        def __post_init__(self) -> None:
            _validate_unit_interval(self.total_score, "total_score")

    @dataclass
    class MatchResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        job_id: str
        total_candidates: int
        results: List[MatchResultItem] = field(default_factory=list)

    @dataclass
    class InterviewCreate(_SchemaBaseMixin):  # type: ignore[no-redef]
        interview_id: str
        candidate_id: str
        job_id: str
        interviewer_id: str
        stage: str = "technical"
        scheduled_at: str = field(default_factory=_utc_now_iso)
        competencies: List[str] = field(default_factory=list)

        def __post_init__(self) -> None:
            _validate_non_empty(self.interview_id, "interview_id")
            _validate_non_empty(self.candidate_id, "candidate_id")

    @dataclass
    class InterviewResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        interview_id: str
        candidate_id: str
        job_id: str
        interviewer_id: str
        stage: str
        scheduled_at: str
        status: str = "scheduled"
        competencies: List[str] = field(default_factory=list)
        questions: List[str] = field(default_factory=list)

    @dataclass
    class ScorecardCriterion(_SchemaBaseMixin):  # type: ignore[no-redef]
        competency: str
        rating: int
        evidence: str = ""

        def __post_init__(self) -> None:
            _validate_non_empty(self.competency, "competency")
            if not (1 <= self.rating <= 4):
                raise ValueError("rating must be between 1 and 4")

    @dataclass
    class ScorecardSubmit(_SchemaBaseMixin):  # type: ignore[no-redef]
        scorecard_id: str
        interview_id: str
        candidate_id: str
        interviewer_id: str
        recommendation: Recommendation
        criteria: List[ScorecardCriterion] = field(default_factory=list)
        notes: str = ""

        def __post_init__(self) -> None:
            _validate_non_empty(self.scorecard_id, "scorecard_id")
            _validate_non_empty(self.interview_id, "interview_id")

    @dataclass
    class ScorecardResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        scorecard_id: str
        interview_id: str
        candidate_id: str
        interviewer_id: str
        recommendation: Recommendation
        average_rating: float
        criteria: List[ScorecardCriterion] = field(default_factory=list)
        notes: str = ""
        submitted_at: str = field(default_factory=_utc_now_iso)

    @dataclass
    class FairnessOutcomeInput(_SchemaBaseMixin):  # type: ignore[no-redef]
        candidate_id: str
        selected: bool
        score: float
        attributes: Dict[str, str] = field(default_factory=dict)
        qualified: Optional[bool] = None

        def __post_init__(self) -> None:
            _validate_non_empty(self.candidate_id, "candidate_id")
            _validate_unit_interval(self.score, "score")

    @dataclass
    class FairnessAuditRequest(_SchemaBaseMixin):  # type: ignore[no-redef]
        job_id: str
        protected_attributes: List[str]
        outcomes: List[FairnessOutcomeInput]
        min_group_size: int = 5
        ratio_threshold: float = 0.80

        def __post_init__(self) -> None:
            _validate_non_empty(self.job_id, "job_id")
            if not self.protected_attributes:
                raise ValueError("protected_attributes must be non-empty")
            if not self.outcomes:
                raise ValueError("outcomes must be non-empty")
            if self.min_group_size < 1:
                raise ValueError("min_group_size must be >= 1")
            if not (0.0 < self.ratio_threshold <= 1.0):
                raise ValueError("ratio_threshold must be in (0.0, 1.0]")

    @dataclass
    class FairnessAuditResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        job_id: str
        overall_status: str
        reports: List[Dict[str, Any]] = field(default_factory=list)
        summary: Dict[str, Any] = field(default_factory=dict)
        evaluated_at: str = field(default_factory=_utc_now_iso)

    @dataclass
    class JdLintRequest(_SchemaBaseMixin):  # type: ignore[no-redef]
        text: str
        role_title: str = ""

        def __post_init__(self) -> None:
            _validate_non_empty(self.text, "text")

    @dataclass
    class JdLintIssue(_SchemaBaseMixin):  # type: ignore[no-redef]
        term: str
        category: str
        suggestion: str
        severity: str

    @dataclass
    class JdLintResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        role_title: str
        inclusivity_score: float
        issue_count: int
        issues: List[JdLintIssue] = field(default_factory=list)

    @dataclass
    class AuditLogEntryResponse(_SchemaBaseMixin):  # type: ignore[no-redef]
        entry_id: str
        actor: str
        action: str
        resource: str
        timestamp: str
        entry_hash: str
        prev_hash: str
        metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "PYDANTIC_AVAILABLE",
    "PipelineStage",
    "Recommendation",
    "ErrorResponse",
    "HealthResponse",
    "CandidateCreate",
    "CandidateUpdate",
    "CandidateResponse",
    "ResumeIngestRequest",
    "ResumeIngestResponse",
    "MatchRequest",
    "MatchDimensionScore",
    "MatchResultItem",
    "MatchResponse",
    "InterviewCreate",
    "InterviewResponse",
    "ScorecardCriterion",
    "ScorecardSubmit",
    "ScorecardResponse",
    "FairnessOutcomeInput",
    "FairnessAuditRequest",
    "FairnessAuditResponse",
    "JdLintRequest",
    "JdLintIssue",
    "JdLintResponse",
    "AuditLogEntryResponse",
]
