"""Job description parser extracting required/preferred skills and experience bounds."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from hirelens.core.utils import dedupe_preserve_order, normalize_whitespace
from hirelens.parsing.base import JobDescription, JobRequirement
from hirelens.parsing.education import DegreeLevel, detect_degree_level
from hirelens.parsing.skills import SkillExtractor

_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦‣]|\d+[.)])\s+(.+)$")
_YEARS_RANGE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", re.I)
_YEARS_MIN_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp|relevant)?", re.I)
_COMPANY_RE = re.compile(r"^(?:company|organization|employer)\s*:\s*(.+)$", re.I)
_LOCATION_RE = re.compile(r"^(?:location|office|workplace)\s*:\s*(.+)$", re.I)

_REQUIRED_HEADINGS = (
    "requirements",
    "required",
    "qualifications",
    "must have",
    "must-have",
    "what you bring",
    "minimum qualifications",
    "basic qualifications",
)
_PREFERRED_HEADINGS = (
    "preferred",
    "nice to have",
    "nice-to-have",
    "bonus",
    "plus",
    "good to have",
    "preferred qualifications",
    "desired",
)
_RESPONSIBILITY_HEADINGS = (
    "responsibilities",
    "what you'll do",
    "what you will do",
    "role overview",
    "your impact",
    "day to day",
)
_SENIORITY_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("vp", "executive"),
    ("vice president", "executive"),
    ("chief", "executive"),
    ("director", "director"),
    ("principal", "principal"),
    ("staff", "staff"),
    ("engineering manager", "manager"),
    ("manager", "manager"),
    ("lead", "lead"),
    ("senior", "senior"),
    ("sr.", "senior"),
    ("sr ", "senior"),
    ("intern", "intern"),
    ("junior", "junior"),
    ("jr.", "junior"),
    ("entry", "junior"),
)


def _classify_heading(line: str) -> Optional[str]:
    cleaned = line.strip().lstrip("#").rstrip(":").strip().lower()
    if not cleaned or len(cleaned) > 60:
        return None
    if any(cleaned.startswith(k) or k in cleaned for k in _PREFERRED_HEADINGS):
        return "nice_to_have"
    if any(cleaned.startswith(k) or k in cleaned for k in _REQUIRED_HEADINGS):
        return "must_have"
    if any(cleaned.startswith(k) or k in cleaned for k in _RESPONSIBILITY_HEADINGS):
        return "responsibility"
    return None


def _extract_years_bounds(text: str) -> Tuple[Optional[float], Optional[float]]:
    range_matches = [(float(m.group(1)), float(m.group(2))) for m in _YEARS_RANGE_RE.finditer(text)]
    if range_matches:
        low = min(pair[0] for pair in range_matches)
        high = max(pair[1] for pair in range_matches)
        return low, high
    single_matches = [float(m.group(1)) for m in _YEARS_MIN_RE.finditer(text) if float(m.group(1)) <= 30]
    if single_matches:
        return min(single_matches), None
    return None, None


def _detect_jd_seniority(title: str, text: str) -> str:
    low_title = title.lower()
    for token, level in _SENIORITY_KEYWORDS:
        if token in low_title:
            return level
    low_body = text[:500].lower()
    for token, level in _SENIORITY_KEYWORDS:
        if token in low_body:
            return level
    return "mid"


class JobDescriptionParser:
    """Parse raw job description text into structured requirements and skills."""

    def __init__(self, skill_extractor: Optional[SkillExtractor] = None) -> None:
        self._skills = skill_extractor or SkillExtractor()

    def parse(self, raw_text: str, *, job_id: str = "", title: Optional[str] = None) -> JobDescription:
        """Convert raw JD text into a ``JobDescription`` instance."""
        lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").splitlines()]
        non_empty = [line.strip() for line in lines if line.strip()]
        resolved_title = title or (non_empty[0].lstrip("#").strip() if non_empty else "Untitled Role")

        company: Optional[str] = None
        location: Optional[str] = None
        current_bucket = "responsibility"
        requirements: List[JobRequirement] = []
        bucket_text: Dict[str, List[str]] = {"must_have": [], "nice_to_have": [], "responsibility": []}

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if m := _COMPANY_RE.match(stripped):
                company = normalize_whitespace(m.group(1))
                continue
            if m := _LOCATION_RE.match(stripped):
                location = normalize_whitespace(m.group(1))
                continue

            heading_kind = _classify_heading(stripped)
            if heading_kind is not None:
                current_bucket = heading_kind
                continue

            bullet = _BULLET_RE.match(raw_line)
            if bullet:
                text = normalize_whitespace(bullet.group(1))
                kind = current_bucket
                if any(hint in text.lower() for hint in ("nice to have", "bonus", "is a plus", "preferred")):
                    kind = "nice_to_have"
                skills = [s.canonical for s in self._skills.extract(text)]
                min_y, _ = _extract_years_bounds(text)
                requirements.append(JobRequirement(text=text, kind=kind, skills=skills, min_years=min_y))
                bucket_text[kind].append(text)
            else:
                bucket_text[current_bucket].append(stripped)

        required_skills = dedupe_preserve_order(
            skill
            for req in requirements
            if req.kind == "must_have"
            for skill in req.skills
        )
        preferred_skills = dedupe_preserve_order(
            skill
            for req in requirements
            if req.kind == "nice_to_have"
            for skill in req.skills
        )
        if not required_skills:
            required_skills = [s.canonical for s in self._skills.extract(raw_text)]
        preferred_skills = [s for s in preferred_skills if s not in required_skills]

        must_text = "\n".join(bucket_text["must_have"]) or raw_text
        min_years, max_years = _extract_years_bounds(must_text)
        degree_level, _ = detect_degree_level(must_text)
        education_req = degree_level.value if degree_level is not DegreeLevel.UNKNOWN else None

        return JobDescription(
            job_id=job_id or "jd-unnamed",
            title=resolved_title,
            raw_text=raw_text,
            company=company,
            location=location,
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            min_years_experience=min_years,
            max_years_experience=max_years,
            education_requirement=education_req,
            seniority_level=_detect_jd_seniority(resolved_title, raw_text),
            requirements=requirements,
        )
