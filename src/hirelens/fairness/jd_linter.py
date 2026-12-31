"""Biased and exclusionary language linter for job descriptions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .base import AuditSeverity


@dataclass(frozen=True)
class BiasRule:
    """Lexical rule identifying potentially exclusionary job-post phrasing."""

    category: str
    phrase: str
    suggestion: str
    severity: AuditSeverity
    rationale: str


@dataclass(frozen=True)
class LintMatch:
    """Single detected occurrence of biased phrasing inside a job description."""

    category: str
    phrase: str
    matched_text: str
    suggestion: str
    severity: AuditSeverity
    line_number: int
    start: int
    end: int
    rationale: str

    def to_dict(self) -> dict[str, object]:
        """Serialize match into a JSON-compatible dictionary."""
        return {
            "category": self.category,
            "phrase": self.phrase,
            "matched_text": self.matched_text,
            "suggestion": self.suggestion,
            "severity": self.severity.value,
            "line_number": self.line_number,
            "start": self.start,
            "end": self.end,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class JobPostLintReport:
    """Complete linting result with inclusivity score and suggested rewrite."""

    matches: tuple[LintMatch, ...]
    inclusivity_score: float
    category_counts: dict[str, int]
    rewritten_text: str

    @property
    def has_high_severity(self) -> bool:
        """Return True if any match is HIGH or CRITICAL."""
        return any(m.severity in (AuditSeverity.HIGH, AuditSeverity.CRITICAL) for m in self.matches)


DEFAULT_RULES: tuple[BiasRule, ...] = (
    BiasRule("gendered", "rockstar", "high-performing engineer", AuditSeverity.MEDIUM, "Often deters underrepresented applicants."),
    BiasRule("gendered", "ninja", "skilled specialist", AuditSeverity.MEDIUM, "Informal masculine-coded archetype."),
    BiasRule("gendered", "guru", "subject-matter expert", AuditSeverity.LOW, "Culturally loaded jargon."),
    BiasRule("gendered", "hacker", "builder", AuditSeverity.LOW, "Can carry exclusionary connotations."),
    BiasRule("gendered", "aggressive", "proactive", AuditSeverity.MEDIUM, "Strongly masculine-coded descriptor."),
    BiasRule("gendered", "dominant", "leading", AuditSeverity.MEDIUM, "Masculine-coded wording."),
    BiasRule("gendered", "guys", "team", AuditSeverity.HIGH, "Non-inclusive gendered group term."),
    BiasRule("gendered", "manpower", "staffing capacity", AuditSeverity.HIGH, "Gendered noun with neutral equivalent."),
    BiasRule("gendered", "mankind", "humanity", AuditSeverity.LOW, "Gendered collective noun."),
    BiasRule("gendered", "salesman", "sales representative", AuditSeverity.HIGH, "Gendered job title."),
    BiasRule("ageist", "digital native", "fluent with modern tools", AuditSeverity.HIGH, "Signals age preference."),
    BiasRule("ageist", "young and energetic", "motivated and adaptable", AuditSeverity.CRITICAL, "Direct age-related bias."),
    BiasRule("ageist", "recent grad", "early-career professional", AuditSeverity.MEDIUM, "May exclude career changers."),
    BiasRule("ageist", "fresh blood", "new perspectives", AuditSeverity.HIGH, "Age-biased idiom."),
    BiasRule("ageist", "overqualified", "experienced beyond role scope", AuditSeverity.MEDIUM, "Often used as a proxy for age."),
    BiasRule("ableist", "stand for long periods", "perform core station tasks (accommodations available)", AuditSeverity.MEDIUM, "Exclude unnecessary physical requirements."),
    BiasRule("ableist", "must be able to lift", "may involve moving items (accommodations available)", AuditSeverity.MEDIUM, "Add reasonable accommodation language."),
    BiasRule("ableist", "crazy", "fast-paced", AuditSeverity.LOW, "Ableist colloquialism."),
    BiasRule("ableist", "blind spot", "unexamined gap", AuditSeverity.LOW, "Ableist metaphor."),
    BiasRule("exclusionary", "culture fit", "culture add", AuditSeverity.MEDIUM, "Can reinforce homogeneity."),
    BiasRule("exclusionary", "native english speaker", "proficient in written and spoken English", AuditSeverity.HIGH, "Focus on proficiency, not origin."),
    BiasRule("exclusionary", "work hard, play hard", "collaborative and results-focused", AuditSeverity.LOW, "Can deter caregivers and non-drinkers."),
    BiasRule("exclusionary", "no exceptions", "core requirement", AuditSeverity.LOW, "Signals rigidity on accommodations."),
    BiasRule("jargon", "hit the ground running", "ramp quickly with structured onboarding", AuditSeverity.LOW, "Discourages candidates with transferable skills."),
)

_SEVERITY_PENALTY: dict[AuditSeverity, float] = {
    AuditSeverity.INFO: 1.0,
    AuditSeverity.LOW: 3.0,
    AuditSeverity.MEDIUM: 7.0,
    AuditSeverity.HIGH: 12.0,
    AuditSeverity.CRITICAL: 20.0,
}


def _line_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


class JobDescriptionLinter:
    """Scans job postings for biased phrasing and generates neutral alternatives."""

    def __init__(self, rules: Sequence[BiasRule] | None = None) -> None:
        self.rules: tuple[BiasRule, ...] = tuple(rules if rules is not None else DEFAULT_RULES)
        self._compiled: list[tuple[BiasRule, re.Pattern[str]]] = [
            (rule, re.compile(r"\b" + re.escape(rule.phrase) + r"\b", re.IGNORECASE))
            for rule in sorted(self.rules, key=lambda r: len(r.phrase), reverse=True)
        ]

    def lint(self, text: str) -> JobPostLintReport:
        """Analyze job posting text and return structured findings plus rewrite."""
        matches: list[LintMatch] = []
        occupied: list[tuple[int, int]] = []
        category_counts: dict[str, int] = {}

        for rule, pattern in self._compiled:
            for found in pattern.finditer(text):
                start, end = found.span()
                if any(start < o_end and end > o_start for o_start, o_end in occupied):
                    continue
                occupied.append((start, end))
                category_counts[rule.category] = category_counts.get(rule.category, 0) + 1
                matches.append(
                    LintMatch(
                        category=rule.category,
                        phrase=rule.phrase,
                        matched_text=found.group(0),
                        suggestion=rule.suggestion,
                        severity=rule.severity,
                        line_number=_line_for_offset(text, start),
                        start=start,
                        end=end,
                        rationale=rule.rationale,
                    )
                )

        matches.sort(key=lambda m: (m.start, m.end))
        penalty = sum(_SEVERITY_PENALTY[m.severity] for m in matches)
        score = max(0.0, round(100.0 - penalty, 2))
        rewritten = self._apply_rewrites(text, matches)
        return JobPostLintReport(
            matches=tuple(matches),
            inclusivity_score=score,
            category_counts=category_counts,
            rewritten_text=rewritten,
        )

    @staticmethod
    def _apply_rewrites(text: str, matches: Sequence[LintMatch]) -> str:
        if not matches:
            return text
        pieces: list[str] = []
        cursor = 0
        for match in matches:
            pieces.append(text[cursor : match.start])
            replacement = match.suggestion
            if match.matched_text and match.matched_text[0].isupper():
                replacement = replacement[0].upper() + replacement[1:]
            pieces.append(replacement)
            cursor = match.end
        pieces.append(text[cursor:])
        return "".join(pieces)
