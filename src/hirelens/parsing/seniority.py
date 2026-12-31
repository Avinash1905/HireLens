"""Explainable seniority and career-level classifier for candidates and roles."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Dict, List, Optional, Sequence, Tuple

from hirelens.core.utils import clamp
from hirelens.parsing.base import ExperienceEntry, ResumeDocument


class SeniorityLevel(str, Enum):
    """Ordinal seniority ladder shared across parsing and matching."""

    UNKNOWN = "unknown"
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    STAFF = "staff"
    PRINCIPAL = "principal"
    MANAGER = "manager"
    DIRECTOR = "director"
    EXECUTIVE = "executive"

    @property
    def rank(self) -> int:
        ranks = {
            SeniorityLevel.UNKNOWN: 0,
            SeniorityLevel.INTERN: 1,
            SeniorityLevel.JUNIOR: 2,
            SeniorityLevel.MID: 3,
            SeniorityLevel.SENIOR: 4,
            SeniorityLevel.LEAD: 5,
            SeniorityLevel.STAFF: 6,
            SeniorityLevel.PRINCIPAL: 7,
            SeniorityLevel.MANAGER: 6,
            SeniorityLevel.DIRECTOR: 8,
            SeniorityLevel.EXECUTIVE: 9,
        }
        return ranks[self]


_TITLE_PATTERNS: Tuple[Tuple[SeniorityLevel, re.Pattern[str]], ...] = (
    (SeniorityLevel.EXECUTIVE, re.compile(r"\b(?:cto|ceo|coo|cpo|ciso|chief\s+\w+\s+officer|vp|vice\s+president|svp|evp)\b", re.I)),
    (SeniorityLevel.DIRECTOR, re.compile(r"\b(?:director|head\s+of)\b", re.I)),
    (SeniorityLevel.PRINCIPAL, re.compile(r"\b(?:principal|distinguished|fellow)\b", re.I)),
    (SeniorityLevel.STAFF, re.compile(r"\bstaff\b", re.I)),
    (SeniorityLevel.MANAGER, re.compile(r"\b(?:engineering\s+manager|product\s+manager|tech\s+manager|manager)\b", re.I)),
    (SeniorityLevel.LEAD, re.compile(r"\b(?:tech\s+lead|team\s+lead|technical\s+lead|lead)\b", re.I)),
    (SeniorityLevel.SENIOR, re.compile(r"\b(?:senior|sr\.?|iii|level\s*3|l5)\b", re.I)),
    (SeniorityLevel.INTERN, re.compile(r"\b(?:intern|internship|co-op|trainee|apprentice)\b", re.I)),
    (SeniorityLevel.JUNIOR, re.compile(r"\b(?:junior|jr\.?|entry[- ]level|associate|graduate|new\s+grad)\b", re.I)),
)

_SCOPE_WEIGHTS: Dict[str, float] = {
    "p&l": 2.5,
    "board": 2.5,
    "org-wide": 2.0,
    "organization-wide": 2.0,
    "company-wide": 2.0,
    "roadmap": 1.4,
    "hired": 1.3,
    "managed a team": 1.6,
    "direct reports": 1.6,
    "mentored": 1.0,
    "architected": 1.2,
    "led a team": 1.3,
    "cross-functional": 0.9,
    "strategy": 1.1,
    "stakeholders": 0.8,
}


@dataclass(frozen=True)
class SeniorityAssessment:
    """Detailed seniority prediction with supporting signals."""

    level: SeniorityLevel
    confidence: float
    title_level: SeniorityLevel
    tenure_level: SeniorityLevel
    years_experience: float
    scope_score: float
    signals: List[str] = field(default_factory=list)


def level_from_title(title: str) -> SeniorityLevel:
    """Infer seniority level strictly from a role title."""
    for level, pattern in _TITLE_PATTERNS:
        if pattern.search(title):
            return level
    return SeniorityLevel.MID if title.strip() else SeniorityLevel.UNKNOWN


def level_from_years(years: float) -> SeniorityLevel:
    """Map total years of experience to a baseline IC seniority tier."""
    if years <= 0:
        return SeniorityLevel.UNKNOWN
    if years < 0.75:
        return SeniorityLevel.INTERN
    if years < 2.0:
        return SeniorityLevel.JUNIOR
    if years < 5.0:
        return SeniorityLevel.MID
    if years < 8.5:
        return SeniorityLevel.SENIOR
    if years < 12.0:
        return SeniorityLevel.STAFF
    return SeniorityLevel.PRINCIPAL


class SeniorityClassifier:
    """Classify candidate seniority from title history, tenure, and impact scope."""

    def classify_experience(
        self,
        entries: Sequence[ExperienceEntry],
        *,
        total_months: Optional[int] = None,
        extra_text: str = "",
    ) -> SeniorityAssessment:
        """Predict seniority from experience entries and optional summary text."""
        months = total_months if total_months is not None else sum(e.duration_months for e in entries)
        years = round(months / 12.0, 2)
        tenure_level = level_from_years(years)
        latest_title = entries[0].title if entries else ""
        title_level = level_from_title(latest_title)

        corpus_parts = [extra_text, *(b for e in entries for b in e.bullets)]
        low_corpus = " ".join(corpus_parts).lower()
        scope_hits: List[str] = []
        scope_score = 0.0
        for phrase, weight in _SCOPE_WEIGHTS.items():
            if phrase in low_corpus:
                scope_hits.append(phrase)
                scope_score += weight

        signals: List[str] = []
        if latest_title:
            signals.append(f"latest_title={latest_title!r}->{title_level.value}")
        signals.append(f"years={years}->{tenure_level.value}")
        if scope_hits:
            signals.append(f"scope_markers={','.join(scope_hits[:5])}")

        if title_level in {SeniorityLevel.EXECUTIVE, SeniorityLevel.DIRECTOR, SeniorityLevel.MANAGER}:
            final_level = title_level
            confidence = 0.88 if scope_score >= 1.5 else 0.72
        elif title_level is SeniorityLevel.UNKNOWN:
            final_level = tenure_level
            confidence = 0.58 if tenure_level is not SeniorityLevel.UNKNOWN else 0.25
        elif tenure_level is SeniorityLevel.UNKNOWN:
            final_level = title_level
            confidence = 0.62
        else:
            rank_gap = abs(title_level.rank - tenure_level.rank)
            if rank_gap <= 1:
                final_level = title_level if title_level.rank >= tenure_level.rank else tenure_level
                confidence = 0.90
            elif title_level.rank > tenure_level.rank:
                final_level = title_level if scope_score >= 2.0 else tenure_level
                confidence = 0.70 if scope_score >= 2.0 else 0.60
            else:
                final_level = tenure_level if scope_score >= 2.0 else title_level
                confidence = 0.68

        if scope_score >= 3.0 and final_level is SeniorityLevel.MID:
            final_level = SeniorityLevel.SENIOR
            signals.append("promoted_by_scope_score")

        return SeniorityAssessment(
            level=final_level,
            confidence=round(clamp(confidence, 0.0, 1.0), 3),
            title_level=title_level,
            tenure_level=tenure_level,
            years_experience=years,
            scope_score=round(scope_score, 2),
            signals=signals,
        )

    def classify_document(self, doc: ResumeDocument) -> SeniorityAssessment:
        """Convenience wrapper classifying a parsed ``ResumeDocument``."""
        return self.classify_experience(
            doc.experience,
            total_months=doc.total_experience_months or None,
            extra_text=doc.summary,
        )
