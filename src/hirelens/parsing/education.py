"""Academic education and professional certification parsers."""

from __future__ import annotations

from enum import Enum
import re
from typing import Dict, List, Optional, Tuple

from hirelens.core.utils import normalize_whitespace
from hirelens.parsing.base import CertificationEntry, EducationEntry


class DegreeLevel(str, Enum):
    """Ordinal hierarchy of academic credentials."""

    UNKNOWN = "unknown"
    HIGH_SCHOOL = "high_school"
    BOOTCAMP = "bootcamp"
    CERTIFICATE = "certificate"
    ASSOCIATE = "associate"
    BACHELOR = "bachelor"
    MASTER = "master"
    DOCTORATE = "doctorate"

    @property
    def rank(self) -> int:
        order = {
            DegreeLevel.UNKNOWN: 0,
            DegreeLevel.HIGH_SCHOOL: 1,
            DegreeLevel.BOOTCAMP: 2,
            DegreeLevel.CERTIFICATE: 2,
            DegreeLevel.ASSOCIATE: 3,
            DegreeLevel.BACHELOR: 4,
            DegreeLevel.MASTER: 5,
            DegreeLevel.DOCTORATE: 6,
        }
        return order[self]


_DEGREE_PATTERNS: List[Tuple[DegreeLevel, re.Pattern[str]]] = [
    (DegreeLevel.DOCTORATE, re.compile(r"\b(?:ph\.?\s*d\.?|doctor(?:ate)?\s+of\s+philosophy|d\.?\s*phil\.?|sc\.?\s*d\.?)\b", re.I)),
    (DegreeLevel.MASTER, re.compile(r"\b(?:m\.?\s*s\.?(?:c\.?)?|m\.?\s*eng\.?|m\.?\s*tech\.?|m\.?\s*b\.?\s*a\.?|master(?:'s)?(?:\s+of\s+[a-z\s]+)?)\b", re.I)),
    (DegreeLevel.BACHELOR, re.compile(r"\b(?:b\.?\s*s\.?(?:c\.?)?|b\.?\s*eng\.?|b\.?\s*tech\.?|b\.?\s*a\.?|bachelor(?:'s)?(?:\s+of\s+[a-z\s]+)?)\b", re.I)),
    (DegreeLevel.ASSOCIATE, re.compile(r"\b(?:a\.?\s*s\.?|a\.?\s*a\.?|associate(?:'s)?(?:\s+of\s+[a-z\s]+)?)\b", re.I)),
    (DegreeLevel.BOOTCAMP, re.compile(r"\b(?:bootcamp|immersive\s+program|fellowship)\b", re.I)),
    (DegreeLevel.HIGH_SCHOOL, re.compile(r"\b(?:high\s+school|ged|secondary\s+diploma)\b", re.I)),
]
_INSTITUTION_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:of|and|for|at|the|[A-Z][A-Za-z0-9&'.\-]*))*?\s*"
    r"(?:University|College|Institute\s+of\s+Technology|Institute|School|Polytechnic|Academy))\b"
)
_FIELD_RE = re.compile(r"\b(?:in|of)\s+([A-Z][A-Za-z&/]+(?:\s+[A-Za-z&/]+){0,3})")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_GPA_RE = re.compile(r"\b(?:GPA|CGPA)[:\s]*([0-9]+(?:\.[0-9]+)?(?:\s*/\s*[0-9]+(?:\.[0-9]+)?)?)", re.I)
_HONORS_TERMS = (
    "summa cum laude",
    "magna cum laude",
    "cum laude",
    "first class",
    "distinction",
    "dean's list",
    "honors",
    "valedictorian",
)
_KNOWN_ISSUERS: Dict[str, str] = {
    "aws": "Amazon Web Services",
    "amazon web services": "Amazon Web Services",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google": "Google",
    "azure": "Microsoft",
    "microsoft": "Microsoft",
    "cncf": "CNCF",
    "cka": "CNCF",
    "ckad": "CNCF",
    "hashicorp": "HashiCorp",
    "cisco": "Cisco",
    "comptia": "CompTIA",
    "pmi": "PMI",
    "scrum": "Scrum Alliance",
    "databricks": "Databricks",
    "snowflake": "Snowflake",
    "oracle": "Oracle",
    "coursera": "Coursera",
}
_CRED_ID_RE = re.compile(r"(?:ID|Credential\s*ID|License)[:\s#]*([A-Za-z0-9\-]{5,})", re.I)
_EXPIRES_RE = re.compile(r"(?:exp(?:ires|iry|\.)?[:\s]*)(20\d{2})", re.I)


def detect_degree_level(text: str) -> Tuple[DegreeLevel, Optional[str]]:
    """Return the highest ``DegreeLevel`` matched in ``text`` and the matched label."""
    for level, pattern in _DEGREE_PATTERNS:
        match = pattern.search(text)
        if match:
            return level, normalize_whitespace(match.group(0))
    return DegreeLevel.UNKNOWN, None


class EducationParser:
    """Extract structured academic credentials from a resume education section."""

    def parse(self, section_text: str) -> List[EducationEntry]:
        """Parse education blocks separated by blank lines or degree lines."""
        blocks = self._split_blocks(section_text)
        entries: List[EducationEntry] = []
        for block in blocks:
            level, degree_label = detect_degree_level(block)
            inst_match = _INSTITUTION_RE.search(block)
            if level is DegreeLevel.UNKNOWN and inst_match is None:
                continue
            years = [int(y) for y in _YEAR_RE.findall(block)]
            field_study = self._extract_field(block, degree_label)
            gpa_match = _GPA_RE.search(block)
            low = block.lower()
            honors = [term for term in _HONORS_TERMS if term in low]
            entries.append(
                EducationEntry(
                    degree=degree_label or level.value.title(),
                    degree_level=level.value,
                    field_of_study=field_study,
                    institution=normalize_whitespace(inst_match.group(1)) if inst_match else None,
                    graduation_year=max(years) if years else None,
                    gpa=gpa_match.group(1).strip() if gpa_match else None,
                    honors=honors,
                    raw_text=normalize_whitespace(block),
                )
            )
        return sorted(entries, key=lambda e: e.graduation_year or 0, reverse=True)

    def _split_blocks(self, text: str) -> List[str]:
        chunks = [c.strip() for c in re.split(r"\n\s*\n+", text.strip()) if c.strip()]
        if len(chunks) > 1:
            return chunks
        lines = [line.strip(" -*•") for line in text.splitlines() if line.strip()]
        grouped: List[str] = []
        current: List[str] = []
        for line in lines:
            level, _ = detect_degree_level(line)
            if level is not DegreeLevel.UNKNOWN and current:
                grouped.append(" | ".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            grouped.append(" | ".join(current))
        return grouped

    def _extract_field(self, block: str, degree_label: Optional[str]) -> Optional[str]:
        search_target = block
        if degree_label:
            idx = block.lower().find(degree_label.lower())
            if idx >= 0:
                search_target = block[idx + len(degree_label) :]
        match = _FIELD_RE.search(search_target)
        if not match:
            return None
        candidate = match.group(1).split(" from ")[0].split(" at ")[0].strip(" ,|-")
        return candidate if len(candidate) >= 3 else None


class CertificationParser:
    """Extract licenses and certifications from resume text."""

    def parse(self, section_text: str) -> List[CertificationEntry]:
        """Parse certification entries one per non-empty line."""
        entries: List[CertificationEntry] = []
        for raw in section_text.splitlines():
            line = normalize_whitespace(raw.strip(" -*•▪"))
            if len(line) < 4:
                continue
            years = [int(y) for y in _YEAR_RE.findall(line)]
            exp_match = _EXPIRES_RE.search(line)
            expires_year = int(exp_match.group(1)) if exp_match else None
            issued_year = next((y for y in years if y != expires_year), years[0] if years else None)
            cred_match = _CRED_ID_RE.search(line)
            issuer = self._detect_issuer(line)
            name = re.split(r"\s*(?:\||—|–|,)\s*(?:issued|expires|20\d{2}|19\d{2})", line, maxsplit=1, flags=re.I)[0]
            entries.append(
                CertificationEntry(
                    name=name.strip(" ,|-"),
                    issuer=issuer,
                    issued_year=issued_year,
                    expires_year=expires_year,
                    credential_id=cred_match.group(1) if cred_match else None,
                )
            )
        return entries

    def _detect_issuer(self, line: str) -> Optional[str]:
        low = line.lower()
        for key, canonical in _KNOWN_ISSUERS.items():
            if re.search(rf"\b{re.escape(key)}\b", low):
                return canonical
        parts = [p.strip() for p in re.split(r"\s*(?:\||—|–|-)\s*", line) if p.strip()]
        if len(parts) >= 2 and not _YEAR_RE.fullmatch(parts[1]):
            return parts[1]
        return None
