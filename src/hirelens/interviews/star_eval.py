"""Structured STAR (Situation, Task, Action, Result) behavioral answer evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import re

_SITUATION_PATTERNS = (
    r"\b(?:when|during|last year|at my previous|we were|there was|context|while working)\b",
    r"\b(?:outage|migration|launch|quarter|sprint|project|incident|team of \d+)\b",
)
_TASK_PATTERNS = (
    r"\b(?:responsible for|tasked with|my goal|needed to|had to|objective|challenge was|owned)\b",
    r"\b(?:deadline|requirement|target was|asked to)\b",
)
_ACTION_PATTERNS = (
    r"\b(?:i built|i designed|i implemented|i led|i analyzed|i refactored|i coordinated|i proposed)\b",
    r"\b(?:step by step|first i|then i|decided to|partnered with|wrote|deployed|benchmarked)\b",
)
_RESULT_PATTERNS = (
    r"\b(?:as a result|resulting in|outcome|reduced|increased|improved|saved|achieved|eliminated)\b",
    r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|sec|min|hr|hours|days|x|k|m|usd|\$)\b",
)


@dataclass(frozen=True)
class StarComponentScore:
    """Detection score and cue hits for one STAR element."""

    present: bool
    score: float  # 0.0..1.0
    matched_cues: tuple[str, ...]


@dataclass(frozen=True)
class StarEvaluation:
    """Complete STAR completeness assessment for one behavioral response."""

    situation: StarComponentScore
    task: StarComponentScore
    action: StarComponentScore
    result: StarComponentScore
    overall_score: float  # 1.0..5.0 rubric scale
    has_quantified_result: bool
    missing_components: tuple[str, ...]
    word_count: int
    coaching_tip: str


def _score_component(text: str, patterns: tuple[str, ...]) -> StarComponentScore:
    hits: list[str] = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            token = m.group(0).strip().lower()
            if token not in hits:
                hits.append(token)
    if not hits:
        return StarComponentScore(present=False, score=0.0, matched_cues=())
    score = min(1.0, 0.45 + 0.25 * (len(hits) - 1))
    return StarComponentScore(present=True, score=round(score, 3), matched_cues=tuple(hits[:5]))


def evaluate_star_answer(answer_text: str) -> StarEvaluation:
    """Evaluate a behavioral interview answer against the STAR framework."""
    cleaned = answer_text.strip()
    word_count = len(cleaned.split()) if cleaned else 0

    situation = _score_component(cleaned, _SITUATION_PATTERNS)
    task = _score_component(cleaned, _TASK_PATTERNS)
    action = _score_component(cleaned, _ACTION_PATTERNS)
    result = _score_component(cleaned, _RESULT_PATTERNS)

    has_metric = bool(
        re.search(r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|sec|min|hr|hours|days|x|k|m)\b", cleaned, re.IGNORECASE)
    )
    if has_metric and result.present:
        result = StarComponentScore(
            present=True,
            score=min(1.0, round(result.score + 0.2, 3)),
            matched_cues=result.matched_cues,
        )

    missing = tuple(
        name
        for name, comp in (
            ("situation", situation),
            ("task", task),
            ("action", action),
            ("result", result),
        )
        if not comp.present
    )

    weighted_ratio = (
        0.20 * situation.score
        + 0.20 * task.score
        + 0.35 * action.score
        + 0.25 * result.score
    )
    if word_count < 20:
        weighted_ratio *= 0.65
    elif word_count > 350:
        weighted_ratio = max(0.0, weighted_ratio - 0.05)

    overall_5 = round(1.0 + 4.0 * max(0.0, min(1.0, weighted_ratio)), 2)

    if not cleaned:
        tip = "Provide a complete example covering Situation, Task, Action, and Result."
    elif missing:
        tip = f"Probe missing STAR element(s): {', '.join(missing)}."
    elif not has_metric:
        tip = "Ask for a quantifiable metric or before/after outcome to confirm impact."
    else:
        tip = "Answer covers all four STAR elements with quantified impact."

    return StarEvaluation(
        situation=situation,
        task=task,
        action=action,
        result=result,
        overall_score=overall_5,
        has_quantified_result=has_metric,
        missing_components=missing,
        word_count=word_count,
        coaching_tip=tip,
    )
