"""Heuristic sectionizer splitting raw resume text into canonical sections."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Dict, List, Optional, Tuple

from hirelens.parsing.base import ResumeSection


class SectionType(str, Enum):
    """Canonical resume section categories."""

    HEADER = "header"
    SUMMARY = "summary"
    EXPERIENCE = "experience"
    EDUCATION = "education"
    SKILLS = "skills"
    PROJECTS = "projects"
    CERTIFICATIONS = "certifications"
    PUBLICATIONS = "publications"
    LANGUAGES = "languages"
    AWARDS = "awards"
    VOLUNTEERING = "volunteering"
    OTHER = "other"


_HEADING_SYNONYMS: Dict[SectionType, Tuple[str, ...]] = {
    SectionType.SUMMARY: (
        "summary",
        "professional summary",
        "executive summary",
        "profile",
        "about",
        "about me",
        "objective",
        "career objective",
        "overview",
    ),
    SectionType.EXPERIENCE: (
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "career history",
        "relevant experience",
        "positions held",
    ),
    SectionType.EDUCATION: (
        "education",
        "academic background",
        "academics",
        "qualifications",
        "educational background",
        "degrees",
    ),
    SectionType.SKILLS: (
        "skills",
        "technical skills",
        "core skills",
        "core competencies",
        "competencies",
        "technologies",
        "tech stack",
        "tools and technologies",
        "expertise",
        "areas of expertise",
    ),
    SectionType.PROJECTS: (
        "projects",
        "selected projects",
        "key projects",
        "personal projects",
        "open source",
        "portfolio",
    ),
    SectionType.CERTIFICATIONS: (
        "certifications",
        "certificates",
        "licenses",
        "licenses and certifications",
        "credentials",
        "professional certifications",
    ),
    SectionType.PUBLICATIONS: (
        "publications",
        "research",
        "papers",
        "patents",
        "talks",
        "presentations",
    ),
    SectionType.LANGUAGES: (
        "languages",
        "spoken languages",
    ),
    SectionType.AWARDS: (
        "awards",
        "honors",
        "honors and awards",
        "achievements",
        "recognition",
    ),
    SectionType.VOLUNTEERING: (
        "volunteering",
        "volunteer experience",
        "community",
        "leadership",
    ),
}

_SYNONYM_LOOKUP: Dict[str, SectionType] = {
    phrase: section_type
    for section_type, phrases in _HEADING_SYNONYMS.items()
    for phrase in phrases
}

_RULE_LINE_RE = re.compile(r"^[=\-_*]{3,}$")
_MD_HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*#*$")
_NON_ALPHA_RE = re.compile(r"[^a-z\s&/]")
_MULTI_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SectionizedResume:
    """Output container holding header text and ordered resume sections."""

    header: str
    sections: List[ResumeSection]

    def by_kind(self, kind: SectionType | str) -> List[ResumeSection]:
        """Return all sections matching a canonical kind."""
        target = kind.value if isinstance(kind, SectionType) else kind.lower()
        return [sec for sec in self.sections if sec.kind == target]

    def combined_text(self, kind: SectionType | str) -> str:
        """Join content of all sections matching ``kind``."""
        return "\n\n".join(sec.content for sec in self.by_kind(kind) if sec.content.strip())

    def as_map(self) -> Dict[str, str]:
        """Return a mapping of section kind to merged content."""
        merged: Dict[str, List[str]] = {}
        for sec in self.sections:
            merged.setdefault(sec.kind, []).append(sec.content)
        return {k: "\n\n".join(parts) for k, parts in merged.items()}


def _clean_heading_candidate(line: str) -> str:
    stripped = line.strip()
    if md := _MD_HEADING_RE.match(stripped):
        stripped = md.group(1).strip()
    stripped = stripped.rstrip(":|-").strip()
    cleaned = _NON_ALPHA_RE.sub(" ", stripped.lower()).replace("&", "and")
    return _MULTI_WS_RE.sub(" ", cleaned).strip()


def _is_heading_style(raw_line: str, next_line: Optional[str]) -> bool:
    stripped = raw_line.strip()
    if not stripped or len(stripped) > 64 or len(stripped.split()) > 6:
        return False
    if _MD_HEADING_RE.match(stripped):
        return True
    if stripped.endswith(":"):
        return True
    if next_line is not None and _RULE_LINE_RE.match(next_line.strip()):
        return True
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if alpha_chars and all(ch.isupper() for ch in alpha_chars):
        return True
    if stripped.istitle() and not stripped.endswith("."):
        return True
    return False


class Sectionizer:
    """Split plain-text resumes into typed ``ResumeSection`` slices."""

    def __init__(self, extra_synonyms: Optional[Dict[str, SectionType]] = None) -> None:
        self._lookup = dict(_SYNONYM_LOOKUP)
        if extra_synonyms:
            for phrase, section_type in extra_synonyms.items():
                self._lookup[_clean_heading_candidate(phrase)] = section_type

    def classify_heading(self, line: str, next_line: Optional[str] = None) -> Optional[SectionType]:
        """Return the ``SectionType`` if ``line`` looks like a section header."""
        if not _is_heading_style(line, next_line):
            return None
        candidate = _clean_heading_candidate(line)
        if not candidate:
            return None
        if candidate in self._lookup:
            return self._lookup[candidate]
        for key, section_type in self._lookup.items():
            if candidate == key or (candidate.startswith(key + " ") and len(candidate.split()) <= 4):
                return section_type
        return None

    def sectionize(self, raw_text: str) -> SectionizedResume:
        """Partition ``raw_text`` into header text and typed sections."""
        lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        boundaries: List[Tuple[int, SectionType, str]] = []
        for idx, line in enumerate(lines):
            nxt = lines[idx + 1] if idx + 1 < len(lines) else None
            section_type = self.classify_heading(line, nxt)
            if section_type is not None:
                boundaries.append((idx, section_type, line.strip().lstrip("#").rstrip(":").strip()))

        if not boundaries:
            return SectionizedResume(header=raw_text.strip(), sections=[])

        header = "\n".join(lines[: boundaries[0][0]]).strip()
        sections: List[ResumeSection] = []
        for pos, (start_idx, sec_type, heading) in enumerate(boundaries):
            body_start = start_idx + 1
            if body_start < len(lines) and _RULE_LINE_RE.match(lines[body_start].strip()):
                body_start += 1
            body_end = boundaries[pos + 1][0] if pos + 1 < len(boundaries) else len(lines)
            content = "\n".join(lines[body_start:body_end]).strip()
            sections.append(
                ResumeSection(
                    kind=sec_type.value,
                    heading=heading,
                    content=content,
                    start_line=start_idx + 1,
                    end_line=body_end,
                )
            )
        return SectionizedResume(header=header, sections=sections)
