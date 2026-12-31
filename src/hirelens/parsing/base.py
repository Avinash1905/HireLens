"""Canonical resume and job-description AST dataclasses and parser protocols."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


class Severity(str, Enum):
    """Diagnostic severity attached to parser warnings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ParseWarning:
    """Non-fatal diagnostic emitted during resume or JD parsing."""

    code: str
    message: str
    severity: Severity = Severity.WARNING
    section: Optional[str] = None


@dataclass(frozen=True)
class ResumeSection:
    """Raw titled slice of a resume document produced by a sectionizer."""

    kind: str
    heading: str
    content: str
    start_line: int
    end_line: int

    @property
    def lines(self) -> List[str]:
        return [line for line in self.content.splitlines() if line.strip()]


@dataclass
class ContactInfo:
    """Extracted candidate identity and reachability details."""

    full_name: Optional[str] = None
    emails: List[str] = field(default_factory=list)
    phones: List[str] = field(default_factory=list)
    location: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_urls: List[str] = field(default_factory=list)
    other_urls: List[str] = field(default_factory=list)

    @property
    def primary_email(self) -> Optional[str]:
        return self.emails[0] if self.emails else None


@dataclass
class SkillItem:
    """Normalized skill mention with optional category and evidence count."""

    canonical: str
    category: str = "general"
    aliases_matched: List[str] = field(default_factory=list)
    occurrences: int = 1
    inferred_years: Optional[float] = None


@dataclass
class ExperienceEntry:
    """Single work-experience role parsed from a resume."""

    title: str
    company: str
    location: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool = False
    duration_months: int = 0
    bullets: List[str] = field(default_factory=list)
    skills: List[str] = field(default_factory=list)
    raw_header: str = ""


@dataclass
class EducationEntry:
    """Academic degree or training record parsed from a resume."""

    degree: str
    degree_level: str = "unknown"
    field_of_study: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[int] = None
    gpa: Optional[str] = None
    honors: List[str] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class CertificationEntry:
    """Professional license or certification record."""

    name: str
    issuer: Optional[str] = None
    issued_year: Optional[int] = None
    expires_year: Optional[int] = None
    credential_id: Optional[str] = None


@dataclass
class ProjectEntry:
    """Portfolio or open-source project block."""

    name: str
    summary: str = ""
    technologies: List[str] = field(default_factory=list)
    url: Optional[str] = None


@dataclass
class ResumeDocument:
    """Fully parsed structured representation of a candidate resume."""

    candidate_id: str
    raw_text: str
    source_path: Optional[str] = None
    contacts: ContactInfo = field(default_factory=ContactInfo)
    summary: str = ""
    sections: List[ResumeSection] = field(default_factory=list)
    experience: List[ExperienceEntry] = field(default_factory=list)
    education: List[EducationEntry] = field(default_factory=list)
    certifications: List[CertificationEntry] = field(default_factory=list)
    projects: List[ProjectEntry] = field(default_factory=list)
    skills: List[SkillItem] = field(default_factory=list)
    total_experience_months: int = 0
    seniority_level: str = "unknown"
    warnings: List[ParseWarning] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def skill_names(self) -> List[str]:
        """Return canonical skill names in order."""
        return [item.canonical for item in self.skills]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the AST into a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class JobRequirement:
    """Single extracted requirement from a job description."""

    text: str
    kind: str  # "must_have", "nice_to_have", "responsibility"
    skills: List[str] = field(default_factory=list)
    min_years: Optional[float] = None


@dataclass
class JobDescription:
    """Structured representation of a target role description."""

    job_id: str
    title: str
    raw_text: str
    company: Optional[str] = None
    location: Optional[str] = None
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    min_years_experience: Optional[float] = None
    max_years_experience: Optional[float] = None
    education_requirement: Optional[str] = None
    seniority_level: str = "unknown"
    requirements: List[JobRequirement] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParseResult:
    """Outcome wrapper returned by resume parsers."""

    document: ResumeDocument
    warnings: List[ParseWarning] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(w.severity is Severity.ERROR for w in self.warnings)


@runtime_checkable
class ResumeParser(Protocol):
    """Protocol implemented by pluggable resume parsers."""

    def parse(self, raw_text: str, *, candidate_id: str = "", source_path: Optional[str] = None) -> ParseResult:
        """Parse raw resume text into a ``ParseResult``."""
        ...


@runtime_checkable
class JDParser(Protocol):
    """Protocol implemented by pluggable job-description parsers."""

    def parse(self, raw_text: str, *, job_id: str = "", title: Optional[str] = None) -> JobDescription:
        """Parse raw job description text into a ``JobDescription``."""
        ...
