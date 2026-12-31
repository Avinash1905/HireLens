"""Versioned LLM prompt templates with deterministic fallback generators."""

from __future__ import annotations

from dataclasses import dataclass
import string
from typing import Callable, Mapping


@dataclass(frozen=True)
class PromptTemplate:
    """Reusable prompt specification with required variables and fallback renderer."""

    name: str
    version: str
    system_prompt: str
    user_template: str
    required_vars: tuple[str, ...]
    fallback_fn: Callable[[Mapping[str, str]], str]

    def render(self, context: Mapping[str, str]) -> tuple[str, str]:
        """Render ``(system_prompt, user_prompt)`` validating required variables."""
        missing = [k for k in self.required_vars if not str(context.get(k, "")).strip()]
        if missing:
            raise ValueError(
                f"Prompt '{self.name}' missing required variable(s): {', '.join(missing)}"
            )
        safe_ctx = {k: str(v).strip() for k, v in context.items()}
        formatter = string.Formatter()
        fields = {
            fname
            for _, fname, _, _ in formatter.parse(self.user_template)
            if fname is not None
        }
        for field in fields:
            safe_ctx.setdefault(field, "N/A")
        return self.system_prompt, self.user_template.format(**safe_ctx)

    def render_fallback(self, context: Mapping[str, str]) -> str:
        """Generate a deterministic response when no LLM provider is configured."""
        return self.fallback_fn(context)


def _fallback_guide(ctx: Mapping[str, str]) -> str:
    role = ctx.get("role_title", "Engineering Role")
    stage = ctx.get("stage", "technical_screen")
    comps = ctx.get("competencies", "core execution")
    return (
        f"Structured {stage} guide for {role}:\n"
        f"1. Warm-up and role context (5 min)\n"
        f"2. Deep-dive prompts covering: {comps} (30 min)\n"
        f"3. Candidate Q&A and next steps (10 min)"
    )


def _fallback_synthesis(ctx: Mapping[str, str]) -> str:
    candidate = ctx.get("candidate_id", "candidate")
    signal = ctx.get("consensus_signal", "lean_yes")
    highlights = ctx.get("highlights", "No highlights provided.")
    risks = ctx.get("risks", "No explicit risks logged.")
    return (
        f"Debrief synthesis for {candidate} (consensus: {signal}):\n"
        f"- Key strengths: {highlights}\n"
        f"- Open concerns: {risks}\n"
        f"- Suggested next step: align on compensation and leveling calibration."
    )


def _fallback_follow_up(ctx: Mapping[str, str]) -> str:
    competency = ctx.get("competency", "general")
    return (
        f"Follow-up probes for {competency}:\n"
        "1. Which specific decision did you personally own and why?\n"
        "2. What metric proved the outcome worked?\n"
        "3. What trade-off or failure mode would you address differently now?"
    )


DEFAULT_PROMPTS: dict[str, PromptTemplate] = {
    "interview_guide": PromptTemplate(
        name="interview_guide",
        version="1.0",
        system_prompt=(
            "You are a structured hiring advisor. Produce unbiased, job-related interview "
            "questions anchored to observable behaviors and time boxes."
        ),
        user_template=(
            "Create a {duration_minutes}-minute {stage} interview guide for '{role_title}' "
            "targeting competencies: {competencies}. JD context:\n{job_summary}"
        ),
        required_vars=("role_title", "stage", "competencies"),
        fallback_fn=_fallback_guide,
    ),
    "debrief_synthesis": PromptTemplate(
        name="debrief_synthesis",
        version="1.0",
        system_prompt=(
            "You summarize interview panel notes factually without speculation or demographic "
            "inference. Highlight consensus, divergences, and concrete evidence."
        ),
        user_template=(
            "Synthesize panel feedback for candidate '{candidate_id}' (preliminary signal: "
            "{consensus_signal}).\nStrengths: {highlights}\nConcerns: {risks}"
        ),
        required_vars=("candidate_id", "consensus_signal"),
        fallback_fn=_fallback_synthesis,
    ),
    "follow_up_probe": PromptTemplate(
        name="follow_up_probe",
        version="1.0",
        system_prompt=(
            "Suggest concise, neutral probing questions that clarify scope, metrics, and "
            "engineering trade-offs without leading the candidate."
        ),
        user_template=(
            "Competency: {competency}\nCandidate answer excerpt:\n{answer_excerpt}\n"
            "Return 3 targeted follow-up questions."
        ),
        required_vars=("competency", "answer_excerpt"),
        fallback_fn=_fallback_follow_up,
    ),
}


def render_with_fallback(
    template_name: str,
    context: Mapping[str, str],
    llm_callable: Callable[[str, str], str] | None = None,
    registry: Mapping[str, PromptTemplate] = DEFAULT_PROMPTS,
) -> tuple[str, bool]:
    """Invoke ``llm_callable`` with rendered prompt or return deterministic fallback.

    Returns ``(output_text, used_fallback)``.
    """
    template = registry.get(template_name)
    if template is None:
        raise KeyError(f"Unknown interview prompt template: {template_name!r}")
    if llm_callable is None:
        return template.render_fallback(context), True
    sys_prompt, user_prompt = template.render(context)
    try:
        response = llm_callable(sys_prompt, user_prompt).strip()
        if not response:
            return template.render_fallback(context), True
        return response, False
    except Exception:
        return template.render_fallback(context), True
