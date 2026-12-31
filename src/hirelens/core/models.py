"""Core domain models for candidates, jobs, interviews, and pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SeniorityLevel(str, Enum):
    """Normalized career seniority tiers."""

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    PRINCIPAL = "principal"
    LEAD = "lead"
    MANAGER = "manager"
    DIRECTOR = "director"
    EXECUTIVE = "executive"
    UNKNOWN = "unknown"


class EducationDegree(str, Enum):
    """Normalized academic degree levels ordered by rank."""

    HIGH_SCHOOL = "high_school"
    ASSOCIATE = "associate"
    BACHELOR = "bachelor"
    MASTER = "master"
    DOCTORATE = "doctorate"
    BOOTCAMP = "bootcamp"
    OTHER = "other"


class EmploymentType(str, Enum):
    """Employment engagement type."""

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"
    FREELANCE = "freelance"
    UNKNOWN = "unknown"


class StageStatus(str, Enum):
    """Status of a candidate within a hiring pipeline stage."""

    PENDING = "pending"
    ACTIVE = "active"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    WITHDRAWN = "withdrawn"


class InterviewKind(str, Enum):
    """Categories of interview rounds."""

    RECRUITER_SCREEN = "recruiter_screen"
    TECHNICAL_SCREEN = "technical_screen"
    SYSTEM_DESIGN = "system_design"
    CODING = "coding"
    BEHAVIORAL = "behavioral"
    HIRING_MANAGER = "hiring_manager"
    FINAL_PANEL = "final_panel"


class Recommendation(str, Enum):
    """Structured interviewer hiring recommendation."""

    STRONG_HIRE = "strong_hire"
    HIRE = "hire"
    LEAN_HIRE = "lean_hire"
    LEAN_NO_HIRE = "lean_no_hire"
    NO_HIRE = "no_hire"
    STRONG_NO_HIRE = "strong_no_hire"


class MatchTier(str, Enum):
    """Discrete suitability band derived from a numeric match score."""

    STRONG = "strong"
    GOOD = "good"
    PARTIAL = "partial"
    WEAK = "weak"


@dataclass(frozen=True, slots=True)
class DateRange:
    """Closed or open-ended calendar date interval."""

    start: date
    end: date | None = None

    def __post_init__(self) -> None:
        if self.end is not None and self.end < self.start:
            raise ValueError(f"DateRange end ({self.end}) precedes start ({self.start})")

    @property
    def is_current(self) -> bool:
        """Return True when the interval has no end date."""
        return self.end is None

    def duration_months(self, *, as_of: date | None = None) -> int:
        """Return approximate whole-month duration of the range."""
        effective_end = self.end or as_of or date.today()
        if effective_end < self.start:
            return 0
        months = (effective_end.year - self.start.year) * 12 + (effective_end.month - self.start.month)
        if effective_end.day >= self.start.day:
            months += 1
        return max(months, 1)


@dataclass(frozen=True, slots=True)
class ContactInfo:
    """Extracted contact coordinates and profile URLs."""

    email: str | None = None
    phone: str | None = None
    location: str | None = None
    linkedin_url: str | None = None
    github_url: str | None = None
    portfolio_url: str | None = None
    other_urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperienceEntry:
    """Single work-experience position extracted from a resume."""

    company: str
    title: str
    date_range: DateRange | None = None
    location: str | None = None
    employment_type: EmploymentType = EmploymentType.FULL_TIME
    highlights: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EducationEntry:
    """Single academic credential entry."""

    institution: str
    degree: EducationDegree = EducationDegree.OTHER
    field_of_study: str | None = None
    graduation_year: int | None = None
    gpa: float | None = None
    honors: str | None = None


@dataclass(frozen=True, slots=True)
class Certification:
    """Professional license or technical certification."""

    name: str
    issuer: str | None = None
    issued_year: int | None = None
    credential_id: str | None = None


@dataclass(slots=True)
class Candidate:
    """Canonical representation of a recruiting candidate."""

    candidate_id: str
    full_name: str
    contacts: ContactInfo = field(default_factory=ContactInfo)
    headline: str | None = None
    summary: str = ""
    seniority: SeniorityLevel = SeniorityLevel.UNKNOWN
    skills: list[str] = field(default_factory=list)
    experience: list[ExperienceEntry] = field(default_factory=list)
    education: list[EducationEntry] = field(default_factory=list)
    certifications: list[Certification] = field(default_factory=list)
    total_experience_months: int = 0
    raw_text: str = ""
    source_filename: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_experience_years(self) -> float:
        """Return total tenure expressed in years rounded to one decimal."""
        return round(self.total_experience_months / 12.0, 1)


@dataclass(frozen=True, slots=True)
class SkillRequirement:
    """Weighted required or preferred skill extracted from a job description."""

    name: str
    required: bool = True
    weight: float = 1.0
    min_years: float | None = None

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError("SkillRequirement weight must be non-negative")


@dataclass(slots=True)
class JobDescription:
    """Structured representation of an open role and its requirements."""

    job_id: str
    title: str
    company: str | None = None
    department: str | None = None
    location: str | None = None
    remote_allowed: bool = False
    seniority: SeniorityLevel = SeniorityLevel.UNKNOWN
    min_years_experience: float = 0.0
    required_skills: list[SkillRequirement] = field(default_factory=list)
    preferred_skills: list[SkillRequirement] = field(default_factory=list)
    responsibilities: list[str] = field(default_factory=list)
    qualifications: list[str] = field(default_factory=list)
    raw_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def all_skill_names(self) -> list[str]:
        """Return all required and preferred skill names preserving order."""
        return [req.name for req in (*self.required_skills, *self.preferred_skills)]


@dataclass(frozen=True, slots=True)
class InterviewFeedback:
    """Structured scorecard submitted by an interviewer."""

    interviewer_id: str
    recommendation: Recommendation
    score: float
    strengths: tuple[str, ...] = ()
    concerns: tuple[str, ...] = ()
    notes: str = ""
    submitted_at: datetime = field(default_factory=_utcnow)

    def __post_init__(self) -> None:
        if not (1.0 <= self.score <= 5.0):
            raise ValueError(f"Feedback score must be in [1.0, 5.0], got {self.score}")


@dataclass(slots=True)
class InterviewRound:
    """Scheduled or completed interview round for an application."""

    round_id: str
    kind: InterviewKind
    scheduled_at: datetime | None = None
    duration_minutes: int = 45
    interviewers: list[str] = field(default_factory=list)
    feedback: list[InterviewFeedback] = field(default_factory=list)

    def average_score(self) -> float | None:
        """Return mean feedback score, or None when no feedback exists."""
        if not self.feedback:
            return None
        return round(sum(item.score for item in self.feedback) / len(self.feedback), 2)


@dataclass(slots=True)
class PipelineStage:
    """Single stage in a recruiting pipeline."""

    stage_id: str
    name: str
    order: int
    status: StageStatus = StageStatus.PENDING
    entered_at: datetime | None = None
    completed_at: datetime | None = None
    rounds: list[InterviewRound] = field(default_factory=list)

    def transition_to(self, status: StageStatus, *, at: datetime | None = None) -> None:
        """Update stage status and record transition timestamps."""
        timestamp = at or _utcnow()
        if status is StageStatus.ACTIVE and self.entered_at is None:
            self.entered_at = timestamp
        if status in {StageStatus.PASSED, StageStatus.FAILED, StageStatus.SKIPPED, StageStatus.WITHDRAWN}:
            self.completed_at = timestamp
        self.status = status


@dataclass(slots=True)
class Application:
    """Links a candidate to a job along with stage history and match metadata."""

    application_id: str
    candidate_id: str
    job_id: str
    stages: list[PipelineStage] = field(default_factory=list)
    match_score: float | None = None
    match_tier: MatchTier | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)

    def current_stage(self) -> PipelineStage | None:
        """Return the active stage or the earliest pending stage."""
        for stage in sorted(self.stages, key=lambda item: item.order):
            if stage.status is StageStatus.ACTIVE:
                return stage
        for stage in sorted(self.stages, key=lambda item: item.order):
            if stage.status is StageStatus.PENDING:
                return stage
        return None
