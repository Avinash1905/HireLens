"""Facilitator-ready markdown debrief generator for hiring panels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .base import InterviewFeedback
from .scorecard import PanelScorecard
from .signals import SignalAlert


@dataclass(frozen=True)
class DebriefContext:
    """Inputs required to render a candidate debrief document."""

    candidate_id: str
    role_title: str
    scorecard: PanelScorecard
    feedback_records: tuple[InterviewFeedback, ...]
    alerts: tuple[SignalAlert, ...] = ()
    candidate_name: str = ""
    level_target: str = ""


def _build_discussion_topics(ctx: DebriefContext) -> list[str]:
    topics: list[str] = []
    if ctx.scorecard.has_strong_no_veto:
        topics.append("Review evidence behind Strong No veto before discussing leveling or offer.")
    if ctx.scorecard.split_decision:
        topics.append("Reconcile split interviewer recommendations with concrete rubric anchors.")
    for comp in ctx.scorecard.competencies:
        if comp.spread >= 2:
            topics.append(
                f"Calibrate '{comp.competency}' scores (spread {comp.min_score}-{comp.max_score})."
            )
    for alert in ctx.alerts:
        if alert.severity.value in {"critical", "warning"}:
            topics.append(f"Clarify alert [{alert.code}]: {alert.message}")
    if not topics:
        topics.append("Confirm consensus, target leveling, and onboarding focus areas.")
    return topics


def generate_debrief_markdown(ctx: DebriefContext) -> str:
    """Render a clean, scannable markdown debrief packet for panel alignment."""
    header_name = ctx.candidate_name.strip() or ctx.candidate_id
    level_suffix = f" ({ctx.level_target})" if ctx.level_target.strip() else ""
    sc = ctx.scorecard

    lines = [
        f"# Interview Debrief: {header_name}",
        f"**Candidate ID:** `{ctx.candidate_id}` | **Role:** {ctx.role_title}{level_suffix}",
        f"**Panel Size:** {sc.panel_size} | **Consensus:** "
        f"`{sc.consensus_signal.value}` | **Blended Score:** {sc.blended_score:.2f}/5.00",
        "",
        "## Signal Snapshot",
        f"- Weighted signal score: {sc.weighted_signal_score:.2f}",
        f"- Weighted competency score: {sc.weighted_competency_score:.2f}",
        f"- Split decision: {'Yes' if sc.split_decision else 'No'}",
        f"- Strong No veto present: {'Yes' if sc.has_strong_no_veto else 'No'}",
        "",
        "## Competency Breakdown",
        "| Competency | Weighted Avg | Min–Max | Spread | Raters |",
        "| --- | ---: | :---: | ---: | ---: |",
    ]

    for comp in sc.competencies:
        lines.append(
            f"| {comp.competency} | {comp.weighted_mean:.2f} | "
            f"{comp.min_score}–{comp.max_score} | {comp.spread} | {comp.num_raters} |"
        )
    if not sc.competencies:
        lines.append("| _No competency scores logged_ | - | - | - | - |")

    lines.extend(["", "## Panel Voices"])
    for rec in ctx.feedback_records:
        stage_label = rec.stage.value.replace("_", " ").title()
        lines.append(
            f"- **{rec.interviewer_id}** ({stage_label}) — `{rec.signal.value}` "
            f"(confidence {rec.confidence:.0%})"
        )

    if sc.strengths:
        lines.extend(["", "## Consolidated Strengths", *[f"- {s}" for s in sc.strengths]])
    if sc.concerns:
        lines.extend(["", "## Consolidated Concerns", *[f"- {c}" for c in sc.concerns]])

    if ctx.alerts:
        lines.extend(["", "## Detected Alerts"])
        for alert in ctx.alerts:
            lines.append(f"- **[{alert.severity.value.upper()}]** `{alert.code}`: {alert.message}")

    topics = _build_discussion_topics(ctx)
    lines.extend(["", "## Debrief Agenda", *[f"{i}. {t}" for i, t in enumerate(topics, start=1)]])
    return "\n".join(lines).strip() + "\n"


def build_debrief_filename(candidate_id: str, role_slug: str) -> str:
    """Return a filesystem-safe markdown filename for a candidate debrief."""
    clean_c = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in candidate_id.strip().lower())
    clean_r = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in role_slug.strip().lower())
    return f"debrief_{clean_c}_{clean_r}.md"
