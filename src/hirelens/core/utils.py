"""Date-range arithmetic, tenure calculation, normalization, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Iterable, List, Optional, Sequence, TypeVar
from urllib.parse import urlparse

T = TypeVar("T")

_MONTH_NAMES = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_CURRENT_TOKENS = {"present", "current", "now", "ongoing", "date", "today"}
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_WS_RE = re.compile(r"\s+")
_ISO_YM_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?$")
_YEAR_RE = re.compile(r"^(\d{4})$")
_MON_YEAR_RE = re.compile(r"^([A-Za-z]{3,9})\.?\s*,?\s*(\d{4})$")


class ValidationError(ValueError):
    """Raised when input data fails a domain validation rule."""


@dataclass(frozen=True, order=True)
class DateRange:
    """Inclusive-ish calendar span where ``end=None`` means ongoing."""

    start: date
    end: Optional[date] = None

    def resolve_end(self, reference_date: Optional[date] = None) -> date:
        """Return concrete end date using ``reference_date`` (default today) if ongoing."""
        end = self.end or reference_date or date.today()
        return max(self.start, end)

    def duration_months(self, reference_date: Optional[date] = None) -> int:
        """Approximate inclusive duration in calendar months."""
        end = self.resolve_end(reference_date)
        months = (end.year - self.start.year) * 12 + (end.month - self.start.month)
        return max(1, months + (1 if end.day >= self.start.day else 0))

    def overlaps(self, other: "DateRange", reference_date: Optional[date] = None) -> bool:
        """Return True when this range shares calendar time with ``other``."""
        a_end = self.resolve_end(reference_date)
        b_end = other.resolve_end(reference_date)
        return self.start <= b_end and other.start <= a_end


def parse_partial_date(raw: str, *, is_end: bool = False) -> Optional[date]:
    """Parse partial resume dates like ``'2021'``, ``'2021-05'``, ``'Jan 2022'``, or ``'Present'``."""
    token = normalize_whitespace(raw).strip(" ,.-")
    if not token:
        return None
    if token.lower() in _CURRENT_TOKENS:
        return None
    if m := _ISO_YM_RE.match(token):
        year, month = int(m.group(1)), min(12, max(1, int(m.group(2))))
        day = int(m.group(3)) if m.group(3) else (28 if is_end else 1)
        return date(year, month, min(28, max(1, day)))
    if m := _MON_YEAR_RE.match(token):
        month = _MONTH_NAMES.get(m.group(1).lower())
        if month is not None:
            return date(int(m.group(2)), month, 28 if is_end else 1)
    if m := _YEAR_RE.match(token):
        year = int(m.group(1))
        return date(year, 12 if is_end else 1, 28 if is_end else 1)
    return None


def merge_ranges(ranges: Sequence[DateRange], reference_date: Optional[date] = None) -> List[DateRange]:
    """Merge overlapping or adjacent date ranges into sorted disjoint spans."""
    if not ranges:
        return []
    ref = reference_date or date.today()
    resolved = sorted((r.start, r.resolve_end(ref)) for r in ranges)
    merged: List[DateRange] = []
    cur_start, cur_end = resolved[0]
    for start, end in resolved[1:]:
        if start <= cur_end or (start.year == cur_end.year and start.month - cur_end.month <= 1):
            cur_end = max(cur_end, end)
        else:
            merged.append(DateRange(cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append(DateRange(cur_start, cur_end))
    return merged


def total_unique_months(ranges: Sequence[DateRange], reference_date: Optional[date] = None) -> int:
    """Calculate total non-overlapping tenure in months across date ranges."""
    ref = reference_date or date.today()
    return sum(span.duration_months(ref) for span in merge_ranges(ranges, ref))


def gap_ranges(
    ranges: Sequence[DateRange],
    *,
    min_gap_months: int = 3,
    reference_date: Optional[date] = None,
) -> List[DateRange]:
    """Identify employment gaps of at least ``min_gap_months`` between merged spans."""
    merged = merge_ranges(ranges, reference_date)
    gaps: List[DateRange] = []
    for prev, nxt in zip(merged, merged[1:]):
        assert prev.end is not None
        months = (nxt.start.year - prev.end.year) * 12 + (nxt.start.month - prev.end.month)
        if months >= min_gap_months:
            gaps.append(DateRange(prev.end, nxt.start))
    return gaps


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces and strip ends."""
    return _WS_RE.sub(" ", text).strip()


def slugify(text: str) -> str:
    """Convert arbitrary text into a lowercase hyphenated identifier."""
    return _SLUG_RE.sub("-", text.lower()).strip("-")


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Restrict ``value`` to the closed interval ``[low, high]``."""
    return max(low, min(high, value))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide ``numerator`` by ``denominator``, returning ``default`` if zero."""
    return numerator / denominator if denominator != 0 else default


def dedupe_preserve_order(items: Iterable[T]) -> List[T]:
    """Return unique elements in first-seen order."""
    seen = set()
    output: List[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def validate_email(email: str) -> str:
    """Validate and normalize an email address."""
    cleaned = email.strip().lower()
    if not _EMAIL_RE.match(cleaned):
        raise ValidationError(f"Invalid email address: {email!r}")
    return cleaned


def validate_url(url: str) -> str:
    """Validate an HTTP(S) URL string."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValidationError(f"Invalid URL: {url!r}")
    return cleaned


def validate_range(value: float, low: float, high: float, name: str = "value") -> float:
    """Assert that ``value`` lies within ``[low, high]``."""
    if not low <= value <= high:
        raise ValidationError(f"{name} must be between {low} and {high}, got {value}")
    return value
