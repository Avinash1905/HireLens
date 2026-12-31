"""Hire/no-hire decision packet builder combining interview and assessment signals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Sequence

from .assessments import AssessmentResult, AssessmentVerdict
from .base import HireSignal
from .scorecard import PanelScorecard
from .signals import FlagSeverity, SignalAlert


class HiringDecision(str, Enum):
    """Final packet outcome presented to the hiring committee."""

    APPROVE_HIRE = "approve_hire"
    HOLD_CALIBRATION = "hold_calibration"
    DECLINE = "decline"


@dataclass(frozen=True)
class DecisionPolicy:
    """Thresholds controlling automated hire packet recommendations."""

    min_panel_size: int = 2
    approve_min_score: float = 3.65
    hold_min_score: float = 3.10
    block_on_strong_no: bool = True
    require_assessment_pass: bool = False


@dataclass(frozen=True)
class DecisionPacket:
    """Auditable hiring decision packet ready for committee sign-off."""

    candidate_id: str
    role_id: str
    decision: HiringDecision
    recommended_signal: HireSignal
    composite_score: float
    panel_size: int
    assessment_verdict: str | None
    blocking_reasons: tuple[str, ...]
    conditions: tuple[str, ...]
    key_strengths: tuple[str, ...]
    key_risks: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the packet into a JSON-compatible dictionary."""
        data = asdict(self)
        data["decision"] = self.decision.value
        data["recommended_signal"] = self.recommended_signal.value
        return data


def build_decision_packet(
    candidate_id: str,
    role_id: str,
    scorecard: PanelScorecard,
    alerts: Sequence[SignalAlert] = (),
    assessment: AssessmentResult | None = None,
    policy: DecisionPolicy | None = None,
) -> DecisionPacket:
    """Combine scorecard, alerts, and optional take-home into a ``DecisionPacket``."""
    pol = policy or DecisionPolicy()
    blocking: list[str] = []
    conditions: list[str] = []

    composite = scorecard.blended_score
    assessment_verdict: str | None = None
    if assessment is not None:
        assessment_verdict = assessment.verdict.value
        composite = round(scorecard.blended_score * 0.75 + assessment.adjusted_score * 0.25, 3)
        if assessment.verdict == AssessmentVerdict.FAIL:
            if pol.require_assessment_pass:
                blocking.append(f"Mandatory take-home assessment failed ({assessment.adjusted_score:.2f}/5).")
            else:
                conditions.append(
                    f"Address take-home gaps ({assessment.adjusted_score:.2f}/5) during committee review."
                )
        elif assessment.verdict == AssessmentVerdict.BORDERLINE:
            conditions.append("Take-home result is borderline; confirm technical depth in debrief.")

    critical_alerts = [a for a in alerts if a.severity == FlagSeverity.CRITICAL]
    for alert in critical_alerts:
        blocking.append(f"Critical alert '{alert.code}': {alert.message}")

    if pol.block_on_strong_no and scorecard.has_strong_no_veto:
        blocking.append("Panel includes at least one Strong No veto.")

    if scorecard.panel_size < pol.min_panel_size:
        conditions.append(
            f"Panel size ({scorecard.panel_size}) is below minimum ({pol.min_panel_size}); gather additional signal."
        )

    if scorecard.split_decision:
        conditions.append("Split interviewer decision requires hiring-committee calibration.")

    if blocking and (scorecard.has_strong_no_veto or critical_alerts or (
        pol.require_assessment_pass and assessment_verdict == AssessmentVerdict.FAIL.value
    )):
        if composite < pol.approve_min_score or critical_alerts:
            decision = HiringDecision.DECLINE if scorecard.has_strong_no_veto and composite < pol.approve_min_score else HiringDecision.HOLD_CALIBRATION
        else:
            decision = HiringDecision.HOLD_CALIBRATION
    elif composite >= pol.approve_min_score and not blocking:
        decision = HiringDecision.HOLD_CALIBRATION if conditions and scorecard.panel_size < pol.min_panel_size else HiringDecision.APPROVE_HIRE
    elif composite >= pol.hold_min_score:
        decision = HiringDecision.HOLD_CALIBRATION
    else:
        decision = HiringDecision.DECLINE

    summary = (
        f"Decision for '{candidate_id}' on role '{role_id}': {decision.value.upper()} "
        f"(composite={composite:.2f}/5.00, panel={scorecard.panel_size}, "
        f"blocking={len(blocking)}, conditions={len(conditions)})."
    )

    return DecisionPacket(
        candidate_id=candidate_id,
        role_id=role_id,
        decision=decision,
        recommended_signal=scorecard.consensus_signal,
        composite_score=composite,
        panel_size=scorecard.panel_size,
        assessment_verdict=assessment_verdict,
        blocking_reasons=tuple(blocking),
        conditions=tuple(conditions),
        key_strengths=scorecard.strengths[:5],
        key_risks=scorecard.concerns[:5],
        summary=summary,
    )
