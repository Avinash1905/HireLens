"""Candidate deduplication and resume AST merging utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from hirelens.core.utils import dedupe_preserve_order
from hirelens.parsing.base import (
    CertificationEntry,
    ContactInfo,
    EducationEntry,
    ExperienceEntry,
    ResumeDocument,
    SkillItem,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DIGITS_RE = re.compile(r"\D")


@dataclass(frozen=True)
class DuplicateMatch:
    """Pair of resume records flagged as likely belonging to the same candidate."""

    primary_id: str
    duplicate_id: str
    score: float
    reasons: Tuple[str, ...]


@dataclass
class DeduplicationResult:
    """Output of deduplicating and merging a batch of candidate resumes."""

    documents: List[ResumeDocument]
    matches: List[DuplicateMatch] = field(default_factory=list)


def _normalize_linkedin(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    low = url.lower().rstrip("/")
    match = re.search(r"linkedin\.com/in/([a-z0-9\-_%]+)", low)
    return match.group(1) if match else low


def _normalize_phone_digits(phone: str) -> str:
    digits = _DIGITS_RE.sub("", phone)
    return digits[-10:] if len(digits) >= 10 else digits


def _jaccard_tokens(left: str, right: str) -> float:
    a = set(_TOKEN_RE.findall(left.lower()))
    b = set(_TOKEN_RE.findall(right.lower()))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _merge_contacts(primary: ContactInfo, secondary: ContactInfo) -> ContactInfo:
    return ContactInfo(
        full_name=primary.full_name or secondary.full_name,
        emails=dedupe_preserve_order([*primary.emails, *secondary.emails]),
        phones=dedupe_preserve_order([*primary.phones, *secondary.phones]),
        location=primary.location or secondary.location,
        linkedin_url=primary.linkedin_url or secondary.linkedin_url,
        github_url=primary.github_url or secondary.github_url,
        portfolio_urls=dedupe_preserve_order([*primary.portfolio_urls, *secondary.portfolio_urls]),
        other_urls=dedupe_preserve_order([*primary.other_urls, *secondary.other_urls]),
    )


def _merge_skills(left: Sequence[SkillItem], right: Sequence[SkillItem]) -> List[SkillItem]:
    merged: Dict[str, SkillItem] = {}
    for item in (*left, *right):
        existing = merged.get(item.canonical)
        if existing is None:
            merged[item.canonical] = SkillItem(
                canonical=item.canonical,
                category=item.category,
                aliases_matched=list(item.aliases_matched),
                occurrences=item.occurrences,
                inferred_years=item.inferred_years,
            )
        else:
            years = [y for y in (existing.inferred_years, item.inferred_years) if y is not None]
            merged[item.canonical] = SkillItem(
                canonical=existing.canonical,
                category=existing.category if existing.category != "general" else item.category,
                aliases_matched=sorted(set(existing.aliases_matched) | set(item.aliases_matched)),
                occurrences=max(existing.occurrences, item.occurrences),
                inferred_years=max(years) if years else None,
            )
    return sorted(merged.values(), key=lambda s: (-s.occurrences, s.canonical))


def _merge_experience(left: Sequence[ExperienceEntry], right: Sequence[ExperienceEntry]) -> List[ExperienceEntry]:
    seen: Set[Tuple[str, str, Optional[int]]] = set()
    output: List[ExperienceEntry] = []
    for entry in (*left, *right):
        key = (
            entry.title.strip().lower(),
            entry.company.strip().lower(),
            entry.start_date.year if entry.start_date else None,
        )
        if key not in seen:
            seen.add(key)
            output.append(entry)
    return output


def _merge_education(left: Sequence[EducationEntry], right: Sequence[EducationEntry]) -> List[EducationEntry]:
    seen: Set[Tuple[str, Optional[str], Optional[int]]] = set()
    output: List[EducationEntry] = []
    for entry in (*left, *right):
        key = (
            entry.degree_level.lower(),
            entry.institution.lower() if entry.institution else None,
            entry.graduation_year,
        )
        if key not in seen:
            seen.add(key)
            output.append(entry)
    return output


def _merge_certifications(
    left: Sequence[CertificationEntry], right: Sequence[CertificationEntry]
) -> List[CertificationEntry]:
    seen: Set[str] = set()
    output: List[CertificationEntry] = []
    for cert in (*left, *right):
        key = cert.name.strip().lower()
        if key not in seen:
            seen.add(key)
            output.append(cert)
    return output


def merge_resume_documents(primary: ResumeDocument, secondary: ResumeDocument) -> ResumeDocument:
    """Merge two parsed resume documents belonging to the same candidate."""
    merged_from = list(primary.metadata.get("merged_candidate_ids", []))
    if secondary.candidate_id not in merged_from:
        merged_from.append(secondary.candidate_id)
    metadata = {**secondary.metadata, **primary.metadata, "merged_candidate_ids": merged_from}
    summary = primary.summary if len(primary.summary) >= len(secondary.summary) else secondary.summary
    return ResumeDocument(
        candidate_id=primary.candidate_id,
        raw_text=primary.raw_text if len(primary.raw_text) >= len(secondary.raw_text) else secondary.raw_text,
        source_path=primary.source_path or secondary.source_path,
        contacts=_merge_contacts(primary.contacts, secondary.contacts),
        summary=summary,
        sections=primary.sections if len(primary.sections) >= len(secondary.sections) else secondary.sections,
        experience=_merge_experience(primary.experience, secondary.experience),
        education=_merge_education(primary.education, secondary.education),
        certifications=_merge_certifications(primary.certifications, secondary.certifications),
        projects=primary.projects if len(primary.projects) >= len(secondary.projects) else secondary.projects,
        skills=_merge_skills(primary.skills, secondary.skills),
        total_experience_months=max(primary.total_experience_months, secondary.total_experience_months),
        seniority_level=primary.seniority_level if primary.seniority_level != "unknown" else secondary.seniority_level,
        warnings=[*primary.warnings, *secondary.warnings],
        metadata=metadata,
    )


class CandidateDeduplicator:
    """Detect and merge duplicate candidate profiles using multi-signal scoring."""

    def __init__(self, threshold: float = 0.78) -> None:
        self.threshold = threshold

    def compare(self, left: ResumeDocument, right: ResumeDocument) -> Optional[DuplicateMatch]:
        """Score similarity between two documents and return a match if above threshold."""
        reasons: List[str] = []
        score = 0.0

        left_emails = {e.lower() for e in left.contacts.emails}
        right_emails = {e.lower() for e in right.contacts.emails}
        if left_emails and (left_emails & right_emails):
            score = max(score, 0.99)
            reasons.append("exact_email")

        l_in, r_in = _normalize_linkedin(left.contacts.linkedin_url), _normalize_linkedin(right.contacts.linkedin_url)
        if l_in and r_in and l_in == r_in:
            score = max(score, 0.96)
            reasons.append("exact_linkedin")

        left_phones = {_normalize_phone_digits(p) for p in left.contacts.phones if len(_normalize_phone_digits(p)) >= 7}
        right_phones = {_normalize_phone_digits(p) for p in right.contacts.phones if len(_normalize_phone_digits(p)) >= 7}
        if left_phones and (left_phones & right_phones):
            score = max(score, 0.85)
            reasons.append("exact_phone")

        l_name = (left.contacts.full_name or "").strip().lower()
        r_name = (right.contacts.full_name or "").strip().lower()
        text_sim = _jaccard_tokens(left.raw_text, right.raw_text)
        if l_name and r_name and l_name == r_name and text_sim >= 0.35:
            fuzzy_score = min(0.95, 0.55 + text_sim * 0.6)
            score = max(score, fuzzy_score)
            reasons.append(f"name_and_text_sim:{text_sim:.2f}")
        elif text_sim >= 0.82:
            score = max(score, text_sim)
            reasons.append(f"high_text_sim:{text_sim:.2f}")

        if score < self.threshold:
            return None
        return DuplicateMatch(
            primary_id=left.candidate_id,
            duplicate_id=right.candidate_id,
            score=round(score, 3),
            reasons=tuple(reasons),
        )

    def deduplicate(self, documents: Sequence[ResumeDocument]) -> DeduplicationResult:
        """Deduplicate and merge a sequence of candidate resumes."""
        unique: List[ResumeDocument] = []
        matches: List[DuplicateMatch] = []
        for doc in documents:
            matched_idx: Optional[int] = None
            best_match: Optional[DuplicateMatch] = None
            for idx, existing in enumerate(unique):
                candidate_match = self.compare(existing, doc)
                if candidate_match is not None and (best_match is None or candidate_match.score > best_match.score):
                    matched_idx = idx
                    best_match = candidate_match
            if matched_idx is not None and best_match is not None:
                unique[matched_idx] = merge_resume_documents(unique[matched_idx], doc)
                matches.append(best_match)
            else:
                unique.append(doc)
        return DeduplicationResult(documents=unique, matches=matches)
