"""Parser turning semi-structured interviewer notes into ``InterviewFeedback``."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .base import HireSignal, InterviewFeedback, InterviewStage

_SIGNAL_MAP: dict[str, HireSignal] = {
    "strong no": HireSignal.STRONG_NO,
    "strong_no": HireSignal.STRONG_NO,
    "strong no hire": HireSignal.STRONG_NO,
    "no hire": HireSignal.NO_HIRE,
    "no_hire": HireSignal.NO_HIRE,
    "no": HireSignal.NO_HIRE,
    "lean no": HireSignal.LEAN_NO,
    "lean_no": HireSignal.LEAN_NO,
    "weak no": HireSignal.LEAN_NO,
    "lean yes": HireSignal.LEAN_YES,
    "lean_yes": HireSignal.LEAN_YES,
    "weak yes": HireSignal.LEAN_YES,
    "yes": HireSignal.HIRE,
    "hire": HireSignal.HIRE,
    "strong yes": HireSignal.STRONG_HIRE,
    "strong hire": HireSignal.STRONG_HIRE,
    "strong_hire": HireSignal.STRONG_HIRE,
}

_STAGE_MAP: dict[str, InterviewStage] = {
    "recruiter": InterviewStage.RECRUITER_SCREEN,
    "recruiter screen": InterviewStage.RECRUITER_SCREEN,
    "tech screen": InterviewStage.TECHNICAL_SCREEN,
    "technical screen": InterviewStage.TECHNICAL_SCREEN,
    "system design": InterviewStage.SYSTEM_DESIGN,
    "design": InterviewStage.SYSTEM_DESIGN,
    "coding": InterviewStage.CODING,
    "behavioral": InterviewStage.BEHAVIORAL,
    "hiring manager": InterviewStage.HIRING_MANAGER,
    "hm": InterviewStage.HIRING_MANAGER,
    "take home": InterviewStage.TAKE_HOME_REVIEW,
    "take-home": InterviewStage.TAKE_HOME_REVIEW,
}

_SCORE_RE = re.compile(r"^\s*[-*]?\s*([A-Za-z0-9_ /&-]+?)\s*[:=]\s*([1-5])(?:\s*/\s*5)?\s*$")
_HEADER_RE = re.compile(r"^\s*([A-Za-z_ ]+?)\s*:\s*(.+?)\s*$")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.+?)\s*$")


@dataclass(frozen=True)
class ParsedFeedbackResult:
    """Parsed feedback record together with non-fatal extraction warnings."""

    feedback: InterviewFeedback
    warnings: tuple[str, ...] = ()


def _normalize_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")


def _parse_signal(raw: str) -> HireSignal | None:
    cleaned = re.sub(r"\s+", " ", raw.strip().lower().replace("-", " "))
    return _SIGNAL_MAP.get(cleaned)


def _parse_stage(raw: str) -> InterviewStage | None:
    cleaned = re.sub(r"\s+", " ", raw.strip().lower().replace("_", " "))
    if cleaned in _STAGE_MAP:
        return _STAGE_MAP[cleaned]
    for stage in InterviewStage:
        if stage.value.replace("_", " ") == cleaned:
            return stage
    return None


def parse_feedback_note(
    raw_text: str,
    default_interviewer_id: str = "unknown_interviewer",
    default_candidate_id: str = "unknown_candidate",
    default_stage: InterviewStage = InterviewStage.TECHNICAL_SCREEN,
) -> ParsedFeedbackResult:
    """Extract structured scores, recommendation, strengths, and concerns from notes."""
    interviewer_id = default_interviewer_id
    candidate_id = default_candidate_id
    stage = default_stage
    signal: HireSignal | None = None
    confidence = 0.8
    scores: dict[str, int] = {}
    strengths: list[str] = []
    concerns: list[str] = []
    body_lines: list[str] = []
    warnings: list[str] = []

    section: str | None = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")
        if low in {"scores", "ratings", "competencies", "rubric scores"}:
            section = "scores"
            continue
        if low in {"strengths", "pros", "positives", "signals"}:
            section = "strengths"
            continue
        if low in {"concerns", "cons", "risks", "gaps", "areas to probe"}:
            section = "concerns"
            continue
        if low in {"notes", "summary", "comments"}:
            section = "notes"
            continue

        if section == "scores":
            sm = _SCORE_RE.match(line)
            if sm:
                scores[_normalize_key(sm.group(1))] = int(sm.group(2))
                continue
        if section == "strengths":
            bm = _BULLET_RE.match(line)
            strengths.append(bm.group(1) if bm else line)
            continue
        if section == "concerns":
            bm = _BULLET_RE.match(line)
            concerns.append(bm.group(1) if bm else line)
            continue
        if section == "notes":
            body_lines.append(line)
            continue

        hm = _HEADER_RE.match(line)
        if hm:
            key = _normalize_key(hm.group(1))
            val = hm.group(2).strip()
            if key in {"interviewer", "interviewer_id", "author"}:
                interviewer_id = val
                continue
            if key in {"candidate", "candidate_id"}:
                candidate_id = val
                continue
            if key in {"stage", "round", "interview_stage"}:
                parsed_stage = _parse_stage(val)
                if parsed_stage:
                    stage = parsed_stage
                else:
                    warnings.append(f"Unrecognized stage '{val}'; defaulted to {stage.value}.")
                continue
            if key in {"decision", "signal", "recommendation", "verdict"}:
                parsed_sig = _parse_signal(val)
                if parsed_sig:
                    signal = parsed_sig
                else:
                    warnings.append(f"Unrecognized hire signal '{val}'.")
                continue
            if key == "confidence":
                try:
                    num = float(val.rstrip("%"))
                    confidence = num / 100.0 if "%" in val or num > 1.0 else num
                    confidence = max(0.0, min(1.0, confidence))
                except ValueError:
                    warnings.append(f"Invalid confidence value '{val}'; kept default 0.8.")
                continue

        sm = _SCORE_RE.match(line)
        if sm:
            scores[_normalize_key(sm.group(1))] = int(sm.group(2))
            continue

        body_lines.append(line)

    if signal is None:
        if scores:
            avg = sum(scores.values()) / len(scores)
            if avg >= 4.5:
                signal = HireSignal.STRONG_HIRE
            elif avg >= 3.7:
                signal = HireSignal.HIRE
            elif avg >= 3.0:
                signal = HireSignal.LEAN_YES
            elif avg >= 2.2:
                signal = HireSignal.LEAN_NO
            else:
                signal = HireSignal.NO_HIRE
            warnings.append("No explicit recommendation header found; inferred from competency scores.")
        else:
            signal = HireSignal.LEAN_NO
            warnings.append("No recommendation or scores found; defaulted to lean_no.")

    feedback = InterviewFeedback(
        interviewer_id=interviewer_id,
        candidate_id=candidate_id,
        stage=stage,
        signal=signal,
        competency_scores=scores,
        strengths=tuple(strengths),
        concerns=tuple(concerns),
        notes="\n".join(body_lines),
        confidence=round(confidence, 3),
    )
    return ParsedFeedbackResult(feedback=feedback, warnings=tuple(warnings))
