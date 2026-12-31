"""GDPR, EEOC, and AEDT retention and candidate consent compliance engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Mapping, Sequence


class Regulation(str, Enum):
    """Supported hiring privacy and equal-opportunity frameworks."""

    GDPR = "gdpr"
    EEOC = "eeoc"
    CCPA = "ccpa"
    NYC_LL144 = "nyc_ll144"


class RetentionAction(str, Enum):
    """Action determined for a stored candidate record."""

    RETAIN = "retain"
    ANONYMIZE = "anonymize"
    DELETE = "delete"
    LEGAL_HOLD = "legal_hold"


@dataclass(frozen=True)
class RetentionRule:
    """Retention window and post-expiry action for a given regulation."""

    regulation: Regulation
    max_days: int
    min_days: int = 0
    post_expiry_action: RetentionAction = RetentionAction.ANONYMIZE
    requires_explicit_consent: bool = False


DEFAULT_RETENTION_RULES: dict[Regulation, RetentionRule] = {
    Regulation.GDPR: RetentionRule(
        regulation=Regulation.GDPR,
        max_days=180,
        min_days=0,
        post_expiry_action=RetentionAction.DELETE,
        requires_explicit_consent=True,
    ),
    Regulation.EEOC: RetentionRule(
        regulation=Regulation.EEOC,
        max_days=730,
        min_days=365,
        post_expiry_action=RetentionAction.ANONYMIZE,
        requires_explicit_consent=False,
    ),
    Regulation.CCPA: RetentionRule(
        regulation=Regulation.CCPA,
        max_days=365,
        min_days=0,
        post_expiry_action=RetentionAction.DELETE,
        requires_explicit_consent=False,
    ),
    Regulation.NYC_LL144: RetentionRule(
        regulation=Regulation.NYC_LL144,
        max_days=1095,
        min_days=365,
        post_expiry_action=RetentionAction.ANONYMIZE,
        requires_explicit_consent=True,
    ),
}


@dataclass(frozen=True)
class ConsentRecord:
    """Tracks candidate consent for automated screening and data retention."""

    candidate_id: str
    purpose: str
    granted: bool
    timestamp: datetime
    source: str = "application_portal"
    revoked_at: datetime | None = None

    @property
    def is_active(self) -> bool:
        """Return True when consent was granted and has not been revoked."""
        return self.granted and self.revoked_at is None


@dataclass(frozen=True)
class CandidateDataRecord:
    """Metadata describing a stored candidate profile for retention evaluation."""

    candidate_id: str
    regulations: tuple[Regulation, ...]
    created_at: datetime
    last_activity_at: datetime
    legal_hold: bool = False
    is_hired: bool = False
    consents: tuple[ConsentRecord, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ComplianceDecision:
    """Evaluation output prescribing retention or erasure action for a record."""

    candidate_id: str
    action: RetentionAction
    reasons: tuple[str, ...]
    earliest_delete_date: datetime | None
    mandatory_expiry_date: datetime | None
    missing_consents: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize compliance decision into a JSON-compatible dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "action": self.action.value,
            "reasons": list(self.reasons),
            "earliest_delete_date": self.earliest_delete_date.isoformat() if self.earliest_delete_date else None,
            "mandatory_expiry_date": self.mandatory_expiry_date.isoformat() if self.mandatory_expiry_date else None,
            "missing_consents": list(self.missing_consents),
        }


class RetentionComplianceEngine:
    """Resolves overlapping retention obligations and consent validity."""

    def __init__(
        self,
        rules: Mapping[Regulation, RetentionRule] | None = None,
        required_purposes: Sequence[str] = ("automated_screening",),
    ) -> None:
        self.rules: dict[Regulation, RetentionRule] = dict(rules or DEFAULT_RETENTION_RULES)
        self.required_purposes: tuple[str, ...] = tuple(required_purposes)

    def evaluate(
        self,
        record: CandidateDataRecord,
        as_of: datetime | None = None,
    ) -> ComplianceDecision:
        """Compute retention action, consent gaps, and governing dates."""
        now = as_of or datetime.now(timezone.utc)
        active_consents = {c.purpose for c in record.consents if c.is_active}
        reasons: list[str] = []

        if record.legal_hold:
            return ComplianceDecision(
                candidate_id=record.candidate_id,
                action=RetentionAction.LEGAL_HOLD,
                reasons=("Active legal hold overrides deletion and anonymization.",),
                earliest_delete_date=None,
                mandatory_expiry_date=None,
                missing_consents=(),
            )

        applicable_rules = [self.rules[reg] for reg in record.regulations if reg in self.rules]
        if not applicable_rules:
            return ComplianceDecision(
                candidate_id=record.candidate_id,
                action=RetentionAction.RETAIN,
                reasons=("No retention rules configured for record regulations.",),
                earliest_delete_date=None,
                mandatory_expiry_date=None,
                missing_consents=(),
            )

        missing_consents: list[str] = []
        if any(rule.requires_explicit_consent for rule in applicable_rules):
            for purpose in self.required_purposes:
                if purpose not in active_consents:
                    missing_consents.append(purpose)

        min_days = max(rule.min_days for rule in applicable_rules)
        max_days = min(rule.max_days for rule in applicable_rules)
        earliest_delete = record.last_activity_at + timedelta(days=min_days)
        mandatory_expiry = record.last_activity_at + timedelta(days=max_days)

        revoked_any = any(c.revoked_at is not None for c in record.consents if c.purpose in self.required_purposes)
        if revoked_any:
            reasons.append("Candidate revoked consent for required processing purpose.")
            action = RetentionAction.ANONYMIZE if now < earliest_delete else RetentionAction.DELETE
            return ComplianceDecision(
                candidate_id=record.candidate_id,
                action=action,
                reasons=tuple(reasons),
                earliest_delete_date=earliest_delete,
                mandatory_expiry_date=mandatory_expiry,
                missing_consents=tuple(missing_consents),
            )

        if now >= mandatory_expiry:
            actions = {r.post_expiry_action for r in applicable_rules}
            if RetentionAction.ANONYMIZE in actions and now < earliest_delete:
                action = RetentionAction.ANONYMIZE
                reasons.append("Retention window expired while minimum preservation rule remains active.")
            elif RetentionAction.DELETE in actions:
                action = RetentionAction.DELETE
                reasons.append("Maximum retention period exceeded; record eligible for deletion.")
            else:
                action = RetentionAction.ANONYMIZE
                reasons.append("Maximum retention period exceeded; anonymization required.")
        else:
            action = RetentionAction.RETAIN
            reasons.append(f"Within retention window until {mandatory_expiry.date().isoformat()}.")
            if missing_consents:
                reasons.append("Missing explicit consent for automated processing.")

        return ComplianceDecision(
            candidate_id=record.candidate_id,
            action=action,
            reasons=tuple(reasons),
            earliest_delete_date=earliest_delete,
            mandatory_expiry_date=mandatory_expiry,
            missing_consents=tuple(missing_consents),
        )

    def summarize_batch(
        self,
        records: Sequence[CandidateDataRecord],
        as_of: datetime | None = None,
    ) -> dict[str, object]:
        """Evaluate all records and summarize counts per RetentionAction."""
        decisions = [self.evaluate(rec, as_of=as_of) for rec in records]
        counts: dict[str, int] = {a.value: 0 for a in RetentionAction}
        for d in decisions:
            counts[d.action.value] += 1
        return {
            "total": len(decisions),
            "action_counts": counts,
            "missing_consent_count": sum(1 for d in decisions if d.missing_consents),
            "decisions": [d.to_dict() for d in decisions],
        }
