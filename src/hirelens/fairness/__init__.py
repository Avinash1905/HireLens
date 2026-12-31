"""Fairness, bias auditing, explainability, and compliance utilities for HireLens."""

from .base import (
    AuditContext,
    AuditFinding,
    AuditReport,
    AuditSeverity,
    AuditStatus,
    AuditorRegistry,
    CandidateOutcome,
    FairnessAuditor,
    MetricThreshold,
    build_cohort_index,
    summarize_reports,
)

__all__ = [
    "AuditContext",
    "AuditFinding",
    "AuditReport",
    "AuditSeverity",
    "AuditStatus",
    "AuditorRegistry",
    "CandidateOutcome",
    "FairnessAuditor",
    "MetricThreshold",
    "build_cohort_index",
    "summarize_reports",
]
