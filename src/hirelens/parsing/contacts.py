"""Contact information, social profile, and link extraction for resumes."""

from __future__ import annotations

import re
from typing import List, Optional
from urllib.parse import urlparse

from hirelens.core.utils import dedupe_preserve_order, normalize_whitespace
from hirelens.parsing.base import ContactInfo

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:(?<!\d)(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.\-]\d{3,4}[\s.\-]\d{3,4}(?!\d))"
)
_URL_RE = re.compile(
    r"(?:https?://[^\s<>()\"',;]+|(?:www\.|linkedin\.com/in/|github\.com/)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+)",
    re.IGNORECASE,
)
_LOCATION_RE = re.compile(
    r"\b([A-Z][a-zA-Z.\-]+(?:\s+[A-Z][a-zA-Z.\-]+){0,2}),\s*([A-Z]{2}|[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b"
)
_NAME_TOKEN_RE = re.compile(r"^[A-Z][a-zA-Z'\-.]+$")
_NON_NAME_WORDS = {
    "resume",
    "curriculum",
    "vitae",
    "cv",
    "summary",
    "profile",
    "contact",
    "experience",
    "education",
    "skills",
    "engineer",
    "developer",
    "manager",
    "designer",
    "scientist",
    "architect",
    "analyst",
    "remote",
    "phone",
    "email",
    "linkedin",
    "github",
}
_PORTFOLIO_HINTS = ("portfolio", "dev", "me", "io", "blog", "site", "netlify", "vercel", "github.io")


def _normalize_url(raw: str) -> str:
    cleaned = raw.rstrip(".,;:)]}>")
    if not cleaned.lower().startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    return cleaned


def _normalize_phone(raw: str) -> Optional[str]:
    digits = re.sub(r"\D", "", raw)
    if not 7 <= len(digits) <= 15:
        return None
    if raw.strip().startswith("+"):
        return f"+{digits}"
    if len(digits) == 10:
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+1-{digits[1:4]}-{digits[4:7]}-{digits[7:]}"
    return digits


def _looks_like_name(line: str) -> bool:
    cleaned = normalize_whitespace(line.lstrip("#").strip(" |•-–—"))
    if not cleaned or len(cleaned) > 60:
        return False
    if any(ch.isdigit() for ch in cleaned) or "@" in cleaned or "http" in cleaned.lower():
        return False
    parts = cleaned.split()
    if not 2 <= len(parts) <= 4:
        return False
    if any(part.lower().rstrip(".") in _NON_NAME_WORDS for part in parts):
        return False
    if all(part.isupper() and part.isalpha() for part in parts):
        return True
    return all(_NAME_TOKEN_RE.match(part) for part in parts)


class ContactExtractor:
    """Extract candidate name, location, emails, phone numbers, and URLs."""

    def extract_emails(self, text: str) -> List[str]:
        """Return unique lowercased email addresses in appearance order."""
        return dedupe_preserve_order(match.group(0).lower() for match in _EMAIL_RE.finditer(text))

    def extract_phones(self, text: str) -> List[str]:
        """Return unique normalized phone numbers filtered to plausible digit lengths."""
        phones: List[str] = []
        for match in _PHONE_RE.finditer(text):
            normalized = _normalize_phone(match.group(0))
            if normalized is not None:
                phones.append(normalized)
        return dedupe_preserve_order(phones)

    def extract_urls(self, text: str) -> List[str]:
        """Return unique normalized HTTP(S) URLs found in ``text``."""
        urls: List[str] = []
        for match in _URL_RE.finditer(text):
            candidate = match.group(0)
            if "@" in candidate and not candidate.lower().startswith("http"):
                continue
            urls.append(_normalize_url(candidate))
        return dedupe_preserve_order(urls)

    def infer_name(self, header_text: str) -> Optional[str]:
        """Heuristically identify the candidate's full name from top header lines."""
        for line in header_text.splitlines()[:8]:
            stripped = line.strip()
            if not stripped:
                continue
            first_segment = re.split(r"[|•]", stripped)[0].strip()
            if _looks_like_name(first_segment):
                return " ".join(part.title() if part.isupper() else part for part in first_segment.split())
        return None

    def infer_location(self, header_text: str) -> Optional[str]:
        """Detect a ``City, ST`` or ``City, Country`` pattern in the header."""
        for line in header_text.splitlines()[:10]:
            cleaned = _EMAIL_RE.sub("", line)
            cleaned = _URL_RE.sub("", cleaned)
            match = _LOCATION_RE.search(cleaned)
            if match:
                city, region = match.group(1).strip(), match.group(2).strip()
                if city.lower() not in _NON_NAME_WORDS:
                    return f"{city}, {region}"
        return None

    def extract(self, full_text: str, *, header_text: Optional[str] = None) -> ContactInfo:
        """Build a ``ContactInfo`` object from header and body text."""
        header = header_text if header_text is not None else "\n".join(full_text.splitlines()[:15])
        emails = self.extract_emails(full_text)
        phones = self.extract_phones(header) or self.extract_phones(full_text)
        urls = self.extract_urls(full_text)

        linkedin_url: Optional[str] = None
        github_url: Optional[str] = None
        portfolio_urls: List[str] = []
        other_urls: List[str] = []

        for url in urls:
            host = urlparse(url).netloc.lower().lstrip("www.")
            if "linkedin.com" in host and linkedin_url is None:
                linkedin_url = url
            elif host == "github.com" and github_url is None:
                github_url = url
            elif any(hint in host for hint in _PORTFOLIO_HINTS):
                portfolio_urls.append(url)
            else:
                other_urls.append(url)

        return ContactInfo(
            full_name=self.infer_name(header),
            emails=emails,
            phones=phones,
            location=self.infer_location(header),
            linkedin_url=linkedin_url,
            github_url=github_url,
            portfolio_urls=portfolio_urls,
            other_urls=other_urls,
        )
