"""Fairness auditing, JD bias linting, and compliance audit-log routes."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from fastapi import APIRouter, Query  # type: ignore

    FASTAPI_AVAILABLE = True
except ImportError:
    APIRouter = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False

from hirelens.fairness.base import (
    AuditContext,
    AuditorRegistry,
    CandidateOutcome,
    summarize_reports,
)
from hirelens.fairness.disparate_impact import DisparateImpactAuditor
from hirelens.fairness.parity_metrics import ParityMetricsAuditor

from .schemas import (
    AuditLogEntryResponse,
    FairnessAuditRequest,
    FairnessAuditResponse,
    JdLintIssue,
    JdLintRequest,
    JdLintResponse,
)

BIASED_TERMS: tuple[tuple[str, str, str, str], ...] = (
    ("rockstar", "exclusionary", "skilled engineer", "medium"),
    ("ninja", "exclusionary", "specialist", "medium"),
    ("guru", "exclusionary", "experienced practitioner", "low"),
    ("digital native", "ageist", "proficient with modern tools", "high"),
    ("young and energetic", "ageist", "motivated and collaborative", "high"),
    ("culture fit", "subjective", "values alignment", "medium"),
    ("he/she", "gendered", "they", "low"),
    ("mankind", "gendered", "humanity", "low"),
    ("able-bodied", "ableist", "capable of performing essential duties", "high"),
)


class AdminComplianceService:
    """Service providing fairness audits, JD linting, and tamper-evident audit logs."""

    def __init__(self) -> None:
        self._audit_log: List[AuditLogEntryResponse] = []

    def append_audit(
        self,
        actor: str,
        action: str,
        resource: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AuditLogEntryResponse:
        prev_hash = self._audit_log[-1].entry_hash if self._audit_log else "0" * 64
        timestamp = datetime.now(timezone.utc).isoformat()
        entry_id = f"aud_{uuid.uuid4().hex[:12]}"
        payload = f"{prev_hash}|{entry_id}|{actor}|{action}|{resource}|{timestamp}"
        entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        entry = AuditLogEntryResponse(
            entry_id=entry_id,
            actor=actor,
            action=action,
            resource=resource,
            timestamp=timestamp,
            entry_hash=entry_hash,
            prev_hash=prev_hash,
            metadata=dict(metadata or {}),
        )
        self._audit_log.append(entry)
        return entry

    def list_audit_log(self, action: Optional[str] = None) -> List[AuditLogEntryResponse]:
        items = list(self._audit_log)
        if action is not None:
            items = [e for e in items if e.action == action]
        return items

    def verify_audit_chain(self) -> Dict[str, Any]:
        expected_prev = "0" * 64
        for idx, entry in enumerate(self._audit_log):
            if entry.prev_hash != expected_prev:
                return {"valid": False, "broken_index": idx, "count": len(self._audit_log)}
            payload = (
                f"{entry.prev_hash}|{entry.entry_id}|{entry.actor}|"
                f"{entry.action}|{entry.resource}|{entry.timestamp}"
            )
            recomputed = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if entry.entry_hash != recomputed:
                return {"valid": False, "broken_index": idx, "count": len(self._audit_log)}
            expected_prev = entry.entry_hash
        return {"valid": True, "broken_index": None, "count": len(self._audit_log)}

    def run_fairness_audit(self, payload: FairnessAuditRequest) -> FairnessAuditResponse:
        outcomes = [
            CandidateOutcome(
                candidate_id=o.candidate_id,
                selected=o.selected,
                score=o.score,
                attributes=dict(o.attributes),
                qualified=o.qualified,
            )
            for o in payload.outcomes
        ]
        context = AuditContext(
            job_id=payload.job_id,
            protected_attributes=tuple(payload.protected_attributes),
            min_group_size=payload.min_group_size,
        )
        registry = AuditorRegistry()
        registry.register(DisparateImpactAuditor(ratio_threshold=payload.ratio_threshold))
        registry.register(ParityMetricsAuditor())
        reports = registry.run_all(outcomes, context)
        summary = summarize_reports(reports)

        self.append_audit(
            actor="system",
            action="fairness_audit",
            resource=f"job:{payload.job_id}",
            metadata={"overall_status": summary["overall_status"], "outcomes": len(outcomes)},
        )

        return FairnessAuditResponse(
            job_id=payload.job_id,
            overall_status=summary["overall_status"],
            reports=[r.to_dict() for r in reports],
            summary=summary,
        )

    def lint_job_description(self, payload: JdLintRequest) -> JdLintResponse:
        issues: List[JdLintIssue] = []
        penalty = 0.0
        weights = {"high": 18.0, "medium": 10.0, "low": 5.0}
        for term, category, suggestion, severity in BIASED_TERMS:
            pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
            if pattern.search(payload.text):
                issues.append(
                    JdLintIssue(
                        term=term,
                        category=category,
                        suggestion=suggestion,
                        severity=severity,
                    )
                )
                penalty += weights.get(severity, 5.0)
        score = round(max(0.0, 100.0 - penalty), 1)
        self.append_audit(
            actor="system",
            action="jd_lint",
            resource=f"jd:{payload.role_title or 'untitled'}",
            metadata={"issue_count": len(issues), "inclusivity_score": score},
        )
        return JdLintResponse(
            role_title=payload.role_title,
            inclusivity_score=score,
            issue_count=len(issues),
            issues=issues,
        )


default_admin_service = AdminComplianceService()

if FASTAPI_AVAILABLE:
    router = APIRouter(prefix="/api/v1/admin", tags=["admin", "compliance"])

    @router.post("/fairness/audit", response_model=FairnessAuditResponse)
    async def run_fairness_audit(payload: FairnessAuditRequest) -> Any:
        return default_admin_service.run_fairness_audit(payload)

    @router.post("/jd/lint", response_model=JdLintResponse)
    async def lint_jd(payload: JdLintRequest) -> Any:
        return default_admin_service.lint_job_description(payload)

    @router.get("/audit-log", response_model=List[AuditLogEntryResponse])
    async def list_audit_log(action: Optional[str] = Query(default=None)) -> Any:
        return default_admin_service.list_audit_log(action=action)

    @router.get("/audit-log/verify")
    async def verify_audit_chain() -> Any:
        return default_admin_service.verify_audit_chain()

else:
    router = None  # type: ignore[assignment]


__all__ = [
    "AdminComplianceService",
    "BIASED_TERMS",
    "default_admin_service",
    "router",
]
