"""Human-review escalation guardrails for automated hiring decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from .base import AuditReport, AuditSeverity, AuditStatus


class EscalationTier(str, Enum):
    """Target reviewer queue for escalated hiring decisions."""

    AUTO_PROCEED = "auto_proceed"
    RECRUITER_REVIEW = "recruiter_review"
    HIRING_MANAGER_PANEL = "hiring_manager_panel"
    ETHICS_COMMITTEE = "ethics_committee"


_TIER_RANK: dict[EscalationTier, int] = {
    EscalationTier.AUTO_PROCEED: 0,
    EscalationTier.RECRUITER_REVIEW: 1,
    EscalationTier.HIRING_MANAGER_PANEL: 2,
    EscalationTier.ETHICS_COMMITTEE: 3,
}


@dataclass(frozen=True)
class DecisionSnapshot:
    """Inputs evaluated by the human-review escalation policy."""

    candidate_id: str
    score: float
    cutoff: float
    confidence: float = 1.0
    reviewer_scores: tuple[float, ...] = ()
    audit_reports: tuple[AuditReport, ...] = ()
    is_automated_rejection: bool = False
    flags: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class EscalationTrigger:
    """Single rule trigger explaining why human review was requested."""

    code: str
    tier: EscalationTier
    reason: str
    severity: AuditSeverity


@dataclass(frozen=True)
class EscalationDecision:
    """Final routing outcome produced by the escalation policy."""

    candidate_id: str
    tier: EscalationTier
    requires_human_review: bool
    sla_hours: int
    triggers: tuple[EscalationTrigger, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize escalation decision to a JSON-compatible dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "requires_human_review": self.requires_human_review,
            "sla_hours": self.sla_hours,
            "triggers": [
                {
                    "code": t.code,
                    "tier": t.tier.value,
                    "reason": t.reason,
                    "severity": t.severity.value,
                }
                for t in self.triggers
            ],
        }


@dataclass(frozen=True)
class EscalationPolicyConfig:
    """Thresholds controlling human-review escalation rules."""

    borderline_band: float = 0.06
    min_confidence: float = 0.72
    max_reviewer_spread: float = 0.25
    require_human_on_rejection: bool = True
    require_human_on_audit_warn: bool = False
    sla_by_tier: Mapping[EscalationTier, int] = field(
        default_factory=lambda: {
            EscalationTier.AUTO_PROCEED: 0,
            EscalationTier.RECRUITER_REVIEW: 24,
            EscalationTier.HIRING_MANAGER_PANEL: 48,
            EscalationTier.ETHICS_COMMITTEE: 72,
        }
    )


class HumanReviewPolicy:
    """Evaluates candidate decisions against safety and fairness escalation rules."""

    def __init__(self, config: EscalationPolicyConfig | None = None) -> None:
        self.config = config or EscalationPolicyConfig()

    def evaluate(self, snapshot: DecisionSnapshot) -> EscalationDecision:
        """Return the highest-priority escalation decision for a single candidate."""
        triggers: list[EscalationTrigger] = []

        distance = abs(snapshot.score - snapshot.cutoff)
        if distance <= self.config.borderline_band:
            triggers.append(
                EscalationTrigger(
                    code="BORDERLINE_SCORE",
                    tier=EscalationTier.RECRUITER_REVIEW,
                    reason=(
                        f"Score {snapshot.score:.3f} is within {distance:.3f} "
                        f"of cutoff {snapshot.cutoff:.3f}."
                    ),
                    severity=AuditSeverity.MEDIUM,
                )
            )

        if snapshot.confidence < self.config.min_confidence:
            triggers.append(
                EscalationTrigger(
                    code="LOW_MODEL_CONFIDENCE",
                    tier=EscalationTier.HIRING_MANAGER_PANEL,
                    reason=(
                        f"Model confidence {snapshot.confidence:.3f} is below "
                        f"threshold {self.config.min_confidence:.3f}."
                    ),
                    severity=AuditSeverity.HIGH,
                )
            )

        if len(snapshot.reviewer_scores) >= 2:
            spread = max(snapshot.reviewer_scores) - min(snapshot.reviewer_scores)
            if spread > self.config.max_reviewer_spread:
                triggers.append(
                    EscalationTrigger(
                        code="REVIEWER_DISAGREEMENT",
                        tier=EscalationTier.HIRING_MANAGER_PANEL,
                        reason=f"Inter-reviewer score spread {spread:.3f} exceeds {self.config.max_reviewer_spread:.3f}.",
                        severity=AuditSeverity.MEDIUM,
                    )
                )

        if self.config.require_human_on_rejection and snapshot.is_automated_rejection:
            triggers.append(
                EscalationTrigger(
                    code="AUTOMATED_REJECTION_GUARD",
                    tier=EscalationTier.RECRUITER_REVIEW,
                    reason="Policy prohibits fully automated candidate rejection without human sign-off.",
                    severity=AuditSeverity.HIGH,
                )
            )

        for report in snapshot.audit_reports:
            if report.status is AuditStatus.FAIL:
                triggers.append(
                    EscalationTrigger(
                        code="FAIRNESS_AUDIT_FAIL",
                        tier=EscalationTier.ETHICS_COMMITTEE,
                        reason=f"Auditor '{report.auditor_name}' reported FAIL status.",
                        severity=AuditSeverity.CRITICAL,
                    )
                )
            elif self.config.require_human_on_audit_warn and report.status is AuditStatus.WARN:
                triggers.append(
                    EscalationTrigger(
                        code="FAIRNESS_AUDIT_WARN",
                        tier=EscalationTier.RECRUITER_REVIEW,
                        reason=f"Auditor '{report.auditor_name}' reported WARN status.",
                        severity=AuditSeverity.LOW,
                    )
                )

        if snapshot.flags.get("accommodation_requested"):
            triggers.append(
                EscalationTrigger(
                    code="ACCOMMODATION_REVIEW",
                    tier=EscalationTier.RECRUITER_REVIEW,
                    reason="Candidate requested an interview or assessment accommodation.",
                    severity=AuditSeverity.INFO,
                )
            )

        if not triggers:
            tier = EscalationTier.AUTO_PROCEED
        else:
            tier = max((t.tier for t in triggers), key=lambda t: _TIER_RANK[t])

        return EscalationDecision(
            candidate_id=snapshot.candidate_id,
            tier=tier,
            requires_human_review=tier is not EscalationTier.AUTO_PROCEED,
            sla_hours=self.config.sla_by_tier.get(tier, 24),
            triggers=tuple(triggers),
        )

    def evaluate_batch(self, snapshots: Sequence[DecisionSnapshot]) -> dict[str, object]:
        """Evaluate multiple snapshots and return decisions alongside routing summary."""
        decisions = [self.evaluate(snap) for snap in snapshots]
        counts: dict[str, int] = {tier.value: 0 for tier in EscalationTier}
        for decision in decisions:
            counts[decision.tier.value] += 1
        return {
            "total": len(decisions),
            "escalated": sum(1 for d in decisions if d.requires_human_review),
            "tier_counts": counts,
            "decisions": [d.to_dict() for d in decisions],
        }
