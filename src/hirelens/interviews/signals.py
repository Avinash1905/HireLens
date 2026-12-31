"""Red-flag and cross-interviewer contradiction detection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Sequence

from .base import HireSignal, InterviewFeedback


class FlagSeverity(str, Enum):
    """Urgency level of a detected signal anomaly."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class SignalAlert:
    """Single red flag or contradiction discovered in panel feedback."""

    code: str
    severity: FlagSeverity
    message: str
    interviewers: tuple[str, ...] = ()
    competency: str | None = None


_RISK_KEYWORDS: dict[str, str] = {
    "integrity": r"\b(?:plagiariz|dishonest|misrepresent|fabricated|cheated)\w*\b",
    "collaboration_risk": r"\b(?:dismissive|defensive|hostile|arrogant|combative|unwilling to listen)\b",
    "execution_risk": r"\b(?:missed deadline|no ownership|blamed others|unreliable)\b",
    "scope_gap": r"\b(?:struggled with basics|unable to implement|fundamental gap)\b",
}


def detect_feedback_anomalies(
    records: Sequence[InterviewFeedback],
    competency_spread_threshold: int = 2,
) -> tuple[SignalAlert, ...]:
    """Inspect panel feedback for contradictions, mismatches, and risk phrases."""
    alerts: list[SignalAlert] = []
    if not records:
        return ()

    comp_map: dict[str, list[tuple[str, int]]] = {}

    for rec in records:
        # 1. Score-vs-verdict internal mismatch
        if rec.competency_scores:
            avg_score = sum(rec.competency_scores.values()) / len(rec.competency_scores)
            sig_val = rec.signal.numeric_value
            if avg_score >= 4.0 and rec.signal in {HireSignal.NO_HIRE, HireSignal.STRONG_NO}:
                alerts.append(
                    SignalAlert(
                        code="signal_score_mismatch",
                        severity=FlagSeverity.WARNING,
                        message=(
                            f"{rec.interviewer_id} gave high scores (avg {avg_score:.2f}) "
                            f"but submitted '{rec.signal.value}'."
                        ),
                        interviewers=(rec.interviewer_id,),
                    )
                )
            elif avg_score <= 2.3 and rec.signal in {HireSignal.HIRE, HireSignal.STRONG_HIRE}:
                alerts.append(
                    SignalAlert(
                        code="signal_score_mismatch",
                        severity=FlagSeverity.WARNING,
                        message=(
                            f"{rec.interviewer_id} gave low scores (avg {avg_score:.2f}) "
                            f"but submitted '{rec.signal.value}'."
                        ),
                        interviewers=(rec.interviewer_id,),
                    )
                )
            elif abs(avg_score - sig_val) >= 1.8:
                alerts.append(
                    SignalAlert(
                        code="signal_divergence",
                        severity=FlagSeverity.INFO,
                        message=(
                            f"{rec.interviewer_id} verdict ({sig_val:.1f}) diverges from "
                            f"competency average ({avg_score:.2f})."
                        ),
                        interviewers=(rec.interviewer_id,),
                    )
                )

        # 2. Extreme verdict with low interviewer confidence
        if rec.signal in {HireSignal.STRONG_NO, HireSignal.STRONG_HIRE} and rec.confidence < 0.55:
            alerts.append(
                SignalAlert(
                    code="low_confidence_extreme",
                    severity=FlagSeverity.WARNING,
                    message=(
                        f"{rec.interviewer_id} gave '{rec.signal.value}' with low "
                        f"confidence ({rec.confidence:.0%}); probe rationale in debrief."
                    ),
                    interviewers=(rec.interviewer_id,),
                )
            )

        # 3. Evidence gaps on negative decisions
        if rec.signal in {HireSignal.NO_HIRE, HireSignal.STRONG_NO} and not rec.concerns and not rec.notes.strip():
            alerts.append(
                SignalAlert(
                    code="unsubstantiated_no_hire",
                    severity=FlagSeverity.CRITICAL,
                    message=f"{rec.interviewer_id} submitted '{rec.signal.value}' without documented concerns or notes.",
                    interviewers=(rec.interviewer_id,),
                )
            )

        # 4. Risk keyword scan across concerns + notes
        combined_text = " ".join([*rec.concerns, rec.notes])
        for risk_code, pattern in _RISK_KEYWORDS.items():
            match = re.search(pattern, combined_text, re.IGNORECASE)
            if match:
                severity = FlagSeverity.CRITICAL if risk_code == "integrity" else FlagSeverity.WARNING
                alerts.append(
                    SignalAlert(
                        code=f"risk_{risk_code}",
                        severity=severity,
                        message=f"Detected '{match.group(0)}' in {rec.interviewer_id}'s feedback.",
                        interviewers=(rec.interviewer_id,),
                    )
                )

        for comp, val in rec.competency_scores.items():
            comp_map.setdefault(comp.strip().lower(), []).append((rec.interviewer_id, val))

    # 5. Cross-interviewer competency contradictions
    for comp, entries in sorted(comp_map.items()):
        if len(entries) < 2:
            continue
        vals = [v for _, v in entries]
        spread = max(vals) - min(vals)
        if spread >= competency_spread_threshold:
            pair = tuple(id_ for id_, _ in entries)
            sev = FlagSeverity.CRITICAL if spread >= 3 else FlagSeverity.WARNING
            alerts.append(
                SignalAlert(
                    code="competency_contradiction",
                    severity=sev,
                    message=(
                        f"Wide spread ({min(vals)} to {max(vals)}) on '{comp}' across interviewers."
                    ),
                    interviewers=pair,
                    competency=comp,
                )
            )

    order = {FlagSeverity.CRITICAL: 0, FlagSeverity.WARNING: 1, FlagSeverity.INFO: 2}
    alerts.sort(key=lambda a: (order[a.severity], a.code, a.competency or ""))
    return tuple(alerts)


def has_blocking_alerts(alerts: Sequence[SignalAlert]) -> bool:
    """Return True if any alert carries CRITICAL severity."""
    return any(a.severity == FlagSeverity.CRITICAL for a in alerts)
