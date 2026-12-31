"""Deterministic PII redaction and pseudonymization for blind resume review."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Mapping


EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\w)"
)
URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)[^\s<>()]+|\b(?:linkedin|github|gitlab|twitter|x)\.com/[^\s<>()]+",
    re.IGNORECASE,
)
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
ADDRESS_PATTERN = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}"
    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct)\.?\b"
)
ZIP_PATTERN = re.compile(r"\b(?:ZIP|Postal)?\s?\d{5}(?:-\d{4})?\b")
GRAD_YEAR_PATTERN = re.compile(
    r"\b(?:class of|graduated(?:\s+in)?|b\.?s\.?|m\.?s\.?|ph\.?d\.?|b\.?a\.?|m\.?a\.?)"
    r"[,:\s-]{0,6}(19[6-9]\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
PRONOUN_MAP: Mapping[str, str] = {
    "he": "they",
    "she": "they",
    "him": "them",
    "her": "their",
    "his": "their",
    "hers": "theirs",
    "himself": "themselves",
    "herself": "themselves",
    "mr.": "mx.",
    "mrs.": "mx.",
    "ms.": "mx.",
    "miss": "mx.",
}


@dataclass(frozen=True)
class AnonymizationConfig:
    """Controls which PII categories are redacted during blind review."""

    salt: str = "hirelens-blind-v1"
    redact_emails: bool = True
    redact_phones: bool = True
    redact_urls: bool = True
    redact_addresses: bool = True
    redact_ssns: bool = True
    redact_graduation_years: bool = True
    neutralize_pronouns: bool = True
    redact_explicit_names: bool = True
    preserve_token_hash: bool = True


@dataclass(frozen=True)
class RedactionSpan:
    """Records a single redacted entity occurrence and its replacement."""

    category: str
    replacement: str
    count: int


@dataclass(frozen=True)
class AnonymizationResult:
    """Output returned by :class:`ResumeAnonymizer`."""

    anonymized_text: str
    spans: tuple[RedactionSpan, ...]
    token_map: Mapping[str, str] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        """Total number of replacements performed."""
        return sum(span.count for span in self.spans)

    def counts_by_category(self) -> dict[str, int]:
        """Aggregate redaction counts keyed by PII category."""
        totals: dict[str, int] = {}
        for span in self.spans:
            totals[span.category] = totals.get(span.category, 0) + span.count
        return totals


class ResumeAnonymizer:
    """Redacts personally identifiable details from resume text for blind review."""

    def __init__(self, config: AnonymizationConfig | None = None) -> None:
        self.config = config or AnonymizationConfig()

    def _token(self, category: str, value: str) -> str:
        if not self.config.preserve_token_hash:
            return f"[{category.upper()}]"
        digest = hashlib.sha256(
            f"{self.config.salt}:{category}:{value.lower().strip()}".encode("utf-8")
        ).hexdigest()[:8]
        return f"[{category.upper()}_{digest}]"

    def _apply_pattern(
        self,
        text: str,
        pattern: re.Pattern[str],
        category: str,
        token_map: dict[str, str],
        spans: list[RedactionSpan],
    ) -> str:
        count = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal count
            raw = match.group(0)
            token = self._token(category, raw)
            token_map[token] = raw
            count += 1
            return token

        updated = pattern.sub(_replace, text)
        if count:
            spans.append(RedactionSpan(category=category, replacement=f"[{category.upper()}]", count=count))
        return updated

    def _neutralize_pronouns(self, text: str, spans: list[RedactionSpan]) -> str:
        keys = sorted(PRONOUN_MAP, key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")(?=\W|$)", re.IGNORECASE)
        count = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal count
            raw = match.group(0)
            neutral = PRONOUN_MAP[raw.lower()]
            if raw[0].isupper():
                neutral = neutral.capitalize()
            count += 1
            return neutral

        updated = pattern.sub(_replace, text)
        if count:
            spans.append(RedactionSpan(category="pronoun", replacement="neutral", count=count))
        return updated

    def _redact_names(
        self,
        text: str,
        candidate_names: list[str],
        token_map: dict[str, str],
        spans: list[RedactionSpan],
    ) -> str:
        tokens_to_strip = {n.strip() for n in candidate_names if len(n.strip()) >= 2}
        expanded: set[str] = set()
        for name in tokens_to_strip:
            expanded.add(name)
            for part in re.split(r"\s+", name):
                if len(part) >= 2:
                    expanded.add(part)

        if not expanded:
            return text
        ordered = sorted(expanded, key=len, reverse=True)
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in ordered) + r")\b", re.IGNORECASE)
        return self._apply_pattern(text, pattern, "name", token_map, spans)

    def _redact_grad_years(
        self,
        text: str,
        token_map: dict[str, str],
        spans: list[RedactionSpan],
    ) -> str:
        count = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal count
            year = match.group(1)
            token = self._token("grad_year", year)
            token_map[token] = year
            count += 1
            full = match.group(0)
            return full[: -len(year)] + token

        updated = GRAD_YEAR_PATTERN.sub(_replace, text)
        if count:
            spans.append(RedactionSpan(category="grad_year", replacement="[GRAD_YEAR]", count=count))
        return updated

    def anonymize(
        self,
        text: str,
        *,
        candidate_names: list[str] | None = None,
        extra_terms: list[str] | None = None,
    ) -> AnonymizationResult:
        """Anonymize a resume string and return redacted text with audit metadata."""
        token_map: dict[str, str] = {}
        spans: list[RedactionSpan] = []
        current = text

        if self.config.redact_ssns:
            current = self._apply_pattern(current, SSN_PATTERN, "ssn", token_map, spans)
        if self.config.redact_emails:
            current = self._apply_pattern(current, EMAIL_PATTERN, "email", token_map, spans)
        if self.config.redact_urls:
            current = self._apply_pattern(current, URL_PATTERN, "url", token_map, spans)
        if self.config.redact_phones:
            current = self._apply_pattern(current, PHONE_PATTERN, "phone", token_map, spans)
        if self.config.redact_addresses:
            current = self._apply_pattern(current, ADDRESS_PATTERN, "address", token_map, spans)
            current = self._apply_pattern(current, ZIP_PATTERN, "postal", token_map, spans)
        if self.config.redact_graduation_years:
            current = self._redact_grad_years(current, token_map, spans)
        if self.config.redact_explicit_names and candidate_names:
            current = self._redact_names(current, candidate_names, token_map, spans)
        if extra_terms:
            clean_extra = sorted({t.strip() for t in extra_terms if t.strip()}, key=len, reverse=True)
            if clean_extra:
                extra_re = re.compile(
                    r"\b(?:" + "|".join(re.escape(t) for t in clean_extra) + r")\b", re.IGNORECASE
                )
                current = self._apply_pattern(current, extra_re, "school_or_org", token_map, spans)
        if self.config.neutralize_pronouns:
            current = self._neutralize_pronouns(current, spans)

        return AnonymizationResult(
            anonymized_text=current,
            spans=tuple(spans),
            token_map=token_map,
        )

    def deanonymize(self, text: str, token_map: Mapping[str, str]) -> str:
        """Restore original values using a previously captured token map."""
        restored = text
        for token, original in token_map.items():
            restored = restored.replace(token, original)
        return restored
