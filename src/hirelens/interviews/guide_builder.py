"""Build job-description-tailored structured interview guides."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .base import DifficultyLevel, InterviewGuide, InterviewQuestion, InterviewStage
from .question_bank import QuestionBank, QuestionQuery

_SKILL_TO_COMPETENCY: dict[str, str] = {
    "python": "coding_fundamentals",
    "algorithms": "coding_fundamentals",
    "streaming": "coding_fundamentals",
    "sql": "data_modeling",
    "postgresql": "data_modeling",
    "migrations": "data_modeling",
    "distributed": "system_design",
    "queues": "system_design",
    "caching": "system_design",
    "api": "system_design",
    "reliability": "incident_response",
    "observability": "incident_response",
    "leadership": "mentorship",
    "mentoring": "mentorship",
    "roadmap": "product_sense",
    "prioritization": "product_sense",
}


@dataclass(frozen=True)
class JobBrief:
    """Normalized job description input used to tailor an interview guide."""

    role_title: str
    seniority: DifficultyLevel = DifficultyLevel.SENIOR
    required_skills: tuple[str, ...] = ()
    focus_competencies: tuple[str, ...] = ()
    stage: InterviewStage = InterviewStage.TECHNICAL_SCREEN
    duration_minutes: int = 45
    buffer_minutes: int = 10


def infer_competencies(brief: JobBrief) -> tuple[str, ...]:
    """Combine explicit competencies with competencies inferred from JD skills."""
    ordered: list[str] = []
    seen: set[str] = set()
    for comp in brief.focus_competencies:
        key = comp.strip().lower()
        if key and key not in seen:
            ordered.append(key)
            seen.add(key)
    for skill in brief.required_skills:
        mapped = _SKILL_TO_COMPETENCY.get(skill.strip().lower())
        if mapped and mapped not in seen:
            ordered.append(mapped)
            seen.add(mapped)
    return tuple(ordered)


def build_interview_guide(
    brief: JobBrief,
    bank: QuestionBank | None = None,
) -> InterviewGuide:
    """Assemble a time-boxed interview guide tailored to a ``JobBrief``."""
    qbank = bank if bank is not None else QuestionBank()
    question_budget = max(10, brief.duration_minutes - brief.buffer_minutes)
    target_comps = infer_competencies(brief)
    skill_tags = tuple(s.strip().lower() for s in brief.required_skills if s.strip())

    selected: list[InterviewQuestion] = []
    used_ids: set[str] = set()
    used_minutes = 0

    def _try_add(question: InterviewQuestion) -> bool:
        nonlocal used_minutes
        if question.question_id in used_ids:
            return False
        if used_minutes + question.duration_minutes > question_budget:
            return False
        selected.append(question)
        used_ids.add(question.question_id)
        used_minutes += question.duration_minutes
        return True

    # Pass 1: exact stage + competency match preferring JD tags and difficulty.
    for comp in target_comps:
        candidates = qbank.search(
            QuestionQuery(
                stage=brief.stage,
                competencies=(comp,),
                difficulty=brief.seniority,
                preferred_tags=skill_tags,
                exclude_ids=tuple(used_ids),
            )
        )
        if not candidates:
            candidates = qbank.search(
                QuestionQuery(
                    stage=brief.stage,
                    competencies=(comp,),
                    preferred_tags=skill_tags,
                    exclude_ids=tuple(used_ids),
                )
            )
        for q in candidates:
            if _try_add(q):
                break

    # Pass 2: fill remaining budget with stage questions tagged like the JD.
    if used_minutes < question_budget:
        stage_fill = qbank.search(
            QuestionQuery(
                stage=brief.stage,
                preferred_tags=skill_tags,
                exclude_ids=tuple(used_ids),
            )
        )
        for q in stage_fill:
            _try_add(q)

    # Pass 3: pull relevant cross-stage competency questions if still light.
    if not selected and target_comps:
        cross_stage = qbank.search(
            QuestionQuery(
                competencies=target_comps,
                preferred_tags=skill_tags,
                exclude_ids=tuple(used_ids),
            )
        )
        for q in cross_stage:
            _try_add(q)

    covered = tuple(dict.fromkeys([*(q.competency for q in selected), *target_comps]))
    opening = (
        f"Welcome the candidate, introduce the {brief.role_title} scope, "
        "and confirm agenda (5 min)."
    )
    closing = "Reserve final 5 minutes for candidate questions and next-step timeline."

    return InterviewGuide(
        role_title=brief.role_title,
        stage=brief.stage,
        duration_minutes=brief.duration_minutes,
        questions=tuple(selected),
        focus_competencies=covered,
        opening_note=opening,
        closing_note=closing,
    )


def render_guide_markdown(guide: InterviewGuide) -> str:
    """Format an ``InterviewGuide`` as structured markdown for interviewers."""
    lines = [
        f"# Interview Guide: {guide.role_title}",
        f"**Stage:** {guide.stage.value.replace('_', ' ').title()} | "
        f"**Total:** {guide.duration_minutes} min (questions: {guide.planned_minutes} min)",
        f"**Competencies:** {', '.join(guide.focus_competencies) or 'General'}",
        "",
        f"## Opening\n{guide.opening_note}",
        "",
        "## Questions",
    ]
    for idx, q in enumerate(guide.questions, start=1):
        lines.append(
            f"### {idx}. [{q.competency}] ({q.duration_minutes} min, {q.difficulty.value})"
        )
        lines.append(q.prompt)
        if q.follow_ups:
            lines.append("Follow-ups: " + " | ".join(q.follow_ups))
        if q.expected_signals:
            lines.append("Look for: " + ", ".join(q.expected_signals))
        lines.append("")
    lines.append(f"## Closing\n{guide.closing_note}")
    return "\n".join(lines).strip() + "\n"


def validate_guide_coverage(
    guide: InterviewGuide,
    required_competencies: Sequence[str],
) -> tuple[str, ...]:
    """Return required competencies missing from the guide's selected questions."""
    present = {q.competency.lower() for q in guide.questions}
    return tuple(c for c in required_competencies if c.strip().lower() not in present)
