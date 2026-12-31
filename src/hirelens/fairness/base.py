"""Core protocol, schemas, and registry for HireLens fairness auditing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


class AuditSeverity(str, Enum):
    """Severity levels for fairness audit findings."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AuditStatus(str, Enum):
    """Overall pass/warn/fail status for an audit report."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class MetricThreshold:
    """Bounds defining acceptable, warning, and failing ranges for a metric."""

    name: str
    min_acceptable: float | None = None
    max_acceptable: float | None = None
    warn_margin: float = 0.05

    def evaluate(self, value: float) -> AuditStatus:
        """Evaluate a numeric metric value against configured thresholds."""
        if self.min_acceptable is not None:
            if value < self.min_acceptable:
                return AuditStatus.FAIL
            if value < self.min_acceptable + self.warn_margin:
                return AuditStatus.WARN
        if self.max_acceptable is not None:
            if value > self.max_acceptable:
                return AuditStatus.FAIL
            if value > self.max_acceptable - self.warn_margin:
                return AuditStatus.WARN
        return AuditStatus.PASS


@dataclass(frozen=True)
class CandidateOutcome:
    """Single candidate decision record used across fairness auditors."""

    candidate_id: str
    selected: bool
    score: float
    attributes: Mapping[str, str] = field(default_factory=dict)
    qualified: bool | None = None
    stage: str = "final"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score}")

    def group_for(self, attribute: str, default: str = "unknown") -> str:
        """Return the protected attribute group label for this candidate."""
        raw = self.attributes.get(attribute)
        return raw.strip() if raw and raw.strip() else default


@dataclass(frozen=True)
class AuditFinding:
    """Individual issue or observation emitted by a fairness auditor."""

    code: str
    message: str
    severity: AuditSeverity
    attribute: str | None = None
    group: str | None = None
    metric_value: float | None = None
    threshold: float | None = None
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding into a JSON-compatible dictionary."""
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity.value,
            "attribute": self.attribute,
            "group": self.group,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class AuditContext:
    """Execution parameters shared across fairness auditors."""

    job_id: str
    protected_attributes: tuple[str, ...]
    min_group_size: int = 10
    reference_groups: Mapping[str, str] = field(default_factory=dict)
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.min_group_size < 1:
            raise ValueError("min_group_size must be at least 1")


@dataclass(frozen=True)
class AuditReport:
    """Aggregated result produced by a single fairness auditor."""

    auditor_name: str
    status: AuditStatus
    metrics: Mapping[str, Any]
    findings: tuple[AuditFinding, ...] = ()
    summary: str = ""
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def passed(self) -> bool:
        """Return True when status is PASS."""
        return self.status is AuditStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a plain dictionary."""
        return {
            "auditor_name": self.auditor_name,
            "status": self.status.value,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "findings": [f.to_dict() for f in self.findings],
            "evaluated_at": self.evaluated_at.isoformat(),
        }


@runtime_checkable
class FairnessAuditor(Protocol):
    """Protocol implemented by cohort-level fairness auditors."""

    @property
    def name(self) -> str:
        """Unique identifier for the auditor."""

    def audit(
        self,
        outcomes: Sequence[CandidateOutcome],
        context: AuditContext,
    ) -> AuditReport:
        """Execute the audit against a sequence of candidate outcomes."""


class AuditorRegistry:
    """Registry managing named fairness auditors for suite execution."""

    def __init__(self) -> None:
        self._auditors: dict[str, FairnessAuditor] = {}

    def register(self, auditor: FairnessAuditor) -> None:
        """Register an auditor instance, rejecting duplicate names."""
        if auditor.name in self._auditors:
            raise ValueError(f"Auditor already registered: {auditor.name}")
        self._auditors[auditor.name] = auditor

    def unregister(self, name: str) -> None:
        """Remove an auditor by name if registered."""
        self._auditors.pop(name, None)

    def names(self) -> list[str]:
        """Return sorted names of registered auditors."""
        return sorted(self._auditors)

    def run_all(
        self,
        outcomes: Sequence[CandidateOutcome],
        context: AuditContext,
    ) -> list[AuditReport]:
        """Run every registered auditor and return all generated reports."""
        return [auditor.audit(outcomes, context) for auditor in self._auditors.values()]


def build_cohort_index(
    outcomes: Sequence[CandidateOutcome],
    attribute: str,
) -> dict[str, list[CandidateOutcome]]:
    """Group candidate outcomes by the specified protected attribute."""
    groups: dict[str, list[CandidateOutcome]] = defaultdict(list)
    for outcome in outcomes:
        groups[outcome.group_for(attribute)].append(outcome)
    return dict(groups)


def summarize_reports(reports: Sequence[AuditReport]) -> dict[str, Any]:
    """Compute an aggregate executive summary across multiple audit reports."""
    status_counts: dict[str, int] = {s.value: 0 for s in AuditStatus}
    severity_counts: dict[str, int] = {s.value: 0 for s in AuditSeverity}
    for report in reports:
        status_counts[report.status.value] += 1
        for finding in report.findings:
            severity_counts[finding.severity.value] += 1

    if status_counts[AuditStatus.FAIL.value] > 0:
        overall = AuditStatus.FAIL
    elif status_counts[AuditStatus.WARN.value] > 0:
        overall = AuditStatus.WARN
    elif reports and status_counts[AuditStatus.INSUFFICIENT_DATA.value] == len(reports):
        overall = AuditStatus.INSUFFICIENT_DATA
    else:
        overall = AuditStatus.PASS

    return {
        "overall_status": overall.value,
        "report_count": len(reports),
        "status_counts": status_counts,
        "severity_counts": severity_counts,
        "failing_auditors": [r.auditor_name for r in reports if r.status is AuditStatus.FAIL],
    }
