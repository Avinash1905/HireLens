"""Targeted follow-up probing question suggester for live interviews."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

_WE_PATTERN = re.compile(r"\b(?:we|our team|the team)\b", re.IGNORECASE)
_I_PATTERN = re.compile(r"\b(?:i|my|mine)\b", re.IGNORECASE)
_METRIC_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|sec|min|hr|x|k|m|gb|mb|qps|rps)\b", re.IGNORECASE)
_TRADEOFF_PATTERN = re.compile(
    r"\b(?:trade[- ]?off|alternatively|instead of|downside|cost|latency|cons|pros|compromise)\b",
    re.IGNORECASE,
)
_FAILURE_PATTERN = re.compile(
    r"\b(?:fail|failure|outage|retry|fallback|timeout|rollback|incident|bug|edge case)\b",
    re.IGNORECASE,
)
_LEARNING_PATTERN = re.compile(
    r"\b(?:learned|retrospective|next time|improve|would change|takeaway|lesson)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FollowUpSuggestion:
    """Recommended probing question paired with the detected answer gap."""

    gap_type: str
    priority: int  # 1 (highest) .. 3 (lowest)
    question: str
    rationale: str


def _has_personal_ownership_gap(text: str) -> bool:
    we_count = len(_WE_PATTERN.findall(text))
    i_count = len(_I_PATTERN.findall(text))
    return we_count >= 2 and i_count <= 1


def suggest_follow_ups(
    answer_text: str,
    competency: str = "general",
    max_suggestions: int = 3,
) -> tuple[FollowUpSuggestion, ...]:
    """Analyze a candidate response and propose targeted probing follow-ups."""
    cleaned = answer_text.strip()
    if not cleaned:
        return (
            FollowUpSuggestion(
                gap_type="no_response",
                priority=1,
                question="Could you walk me through a concrete example from the last year step by step?",
                rationale="No substantive answer captured yet.",
            ),
        )

    suggestions: list[FollowUpSuggestion] = []
    word_count = len(cleaned.split())
    comp = competency.strip().lower()

    if word_count < 35:
        suggestions.append(
            FollowUpSuggestion(
                gap_type="brevity",
                priority=1,
                question="Can you unpack the exact context, constraints, and key steps you took?",
                rationale=f"Answer is very brief ({word_count} words); needs concrete depth.",
            )
        )

    if _has_personal_ownership_gap(cleaned):
        suggestions.append(
            FollowUpSuggestion(
                gap_type="ownership_ambiguity",
                priority=1,
                question="Which specific parts did you personally own and decide versus the rest of the team?",
                rationale="Response relies heavily on 'we'/'our team' without isolating individual contribution.",
            )
        )

    if not _METRIC_PATTERN.search(cleaned):
        suggestions.append(
            FollowUpSuggestion(
                gap_type="missing_metrics",
                priority=2,
                question="How did you measure success—what concrete metric moved before and after?",
                rationale="No quantified outcome, scale figure, or latency/volume metric mentioned.",
            )
        )

    if comp in {"system_design", "data_modeling", "engineering_judgment", "coding_fundamentals"}:
        if not _TRADEOFF_PATTERN.search(cleaned):
            suggestions.append(
                FollowUpSuggestion(
                    gap_type="missing_tradeoffs",
                    priority=1,
                    question="What alternative design did you consider and why did you reject it?",
                    rationale="Technical decision lacked explicit trade-off comparison.",
                )
            )
        if not _FAILURE_PATTERN.search(cleaned):
            suggestions.append(
                FollowUpSuggestion(
                    gap_type="missing_failure_modes",
                    priority=2,
                    question="How does this behave under partial failure, retries, or unexpected input spikes?",
                    rationale="Failure modes and edge cases were not addressed.",
                )
            )

    if comp in {"incident_response", "collaboration", "mentorship", "behavioral"}:
        if not _LEARNING_PATTERN.search(cleaned):
            suggestions.append(
                FollowUpSuggestion(
                    gap_type="missing_reflection",
                    priority=3,
                    question="Looking back, what would you do differently if you faced the same situation today?",
                    rationale="No retrospective or learning signal captured.",
                )
            )

    if not suggestions:
        suggestions.append(
            FollowUpSuggestion(
                gap_type="depth_check",
                priority=3,
                question="If this had to scale 10x next quarter, what single change would you prioritize first?",
                rationale="Strong baseline answer; stress-test ceiling with a scale constraint.",
            )
        )

    suggestions.sort(key=lambda s: (s.priority, s.gap_type))
    return tuple(suggestions[: max(1, max_suggestions)])


def format_follow_up_checklist(suggestions: Sequence[FollowUpSuggestion]) -> str:
    """Format follow-up prompts as a compact markdown checklist."""
    return "\n".join(
        f"- [P{s.priority} | {s.gap_type}] {s.question}" for s in suggestions
    )
