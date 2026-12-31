"""Work-experience entry parser and overlap-aware career timeline analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import re
from typing import List, Optional, Sequence, Tuple

from hirelens.core.utils import (
    DateRange,
    gap_ranges,
    normalize_whitespace,
    parse_partial_date,
    total_unique_months,
)
from hirelens.parsing.base import ExperienceEntry

_DATE_TOKEN = r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s*,?\s*\d{4}|\d{4}[-/.]\d{1,2}|\d{4})"
_END_TOKEN = rf"(?:{_DATE_TOKEN}|Present|Current|Now|Ongoing|Today)"
_DATE_RANGE_RE = re.compile(rf"({_DATE_TOKEN})\s*(?:-|–|—|to)\s*({_END_TOKEN})", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦‣]|\d+[.)])\s+(.+)$")
_HEADER_SPLIT_RE = re.compile(r"\s*(?:\||—|–|·|\s-\s|\bat\b)\s*", re.IGNORECASE)
_TITLE_HINTS = (
    "engineer",
    "developer",
    "architect",
    "manager",
    "director",
    "lead",
    "principal",
    "staff",
    "senior",
    "junior",
    "intern",
    "analyst",
    "scientist",
    "designer",
    "consultant",
    "specialist",
    "founder",
    "cto",
    "vp",
    "head",
    "sre",
    "devops",
)


@dataclass(frozen=True)
class TimelineSummary:
    """Aggregate career tenure statistics computed from experience entries."""

    total_months: int
    total_years: float
    role_count: int
    average_tenure_months: float
    longest_tenure_months: int
    overlapping_roles: int
    gaps: List[DateRange] = field(default_factory=list)
    frequent_transitions: bool = False


def _looks_like_title(text: str) -> bool:
    low = text.lower()
    return any(hint in low for hint in _TITLE_HINTS)


def _split_title_company(header_without_dates: str) -> Tuple[str, str]:
    cleaned = header_without_dates.strip(" |-–—,")
    if not cleaned:
        return ("Unknown Role", "Unknown Company")
    parts = [p.strip(" ,|-") for p in _HEADER_SPLIT_RE.split(cleaned) if p.strip(" ,|-")]
    if len(parts) == 1:
        return (parts[0], "Unknown Company") if _looks_like_title(parts[0]) else ("Unknown Role", parts[0])
    first, second = parts[0], parts[1]
    if _looks_like_title(second) and not _looks_like_title(first):
        return second, first
    return first, second


class ExperienceParser:
    """Parse experience sections into structured roles and timeline summaries."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self._reference_date = reference_date

    def _extract_date_range(self, line: str) -> Tuple[Optional[DateRange], str, bool]:
        match = _DATE_RANGE_RE.search(line)
        if not match:
            return None, line, False
        start_raw, end_raw = match.group(1), match.group(2)
        start = parse_partial_date(start_raw, is_end=False)
        is_current = end_raw.strip().lower() in {"present", "current", "now", "ongoing", "today"}
        end = None if is_current else parse_partial_date(end_raw, is_end=True)
        if start is None:
            return None, line, False
        remaining = normalize_whitespace(line[: match.start()] + " " + line[match.end() :])
        return DateRange(start=start, end=end), remaining, is_current

    def parse(self, section_text: str) -> List[ExperienceEntry]:
        """Extract chronological ``ExperienceEntry`` records from section text."""
        entries: List[ExperienceEntry] = []
        current: Optional[ExperienceEntry] = None
        pending_header_lines: List[str] = []
        ref = self._reference_date or date.today()

        for raw_line in section_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            bullet_match = _BULLET_RE.match(raw_line)
            if bullet_match:
                if current is not None:
                    current.bullets.append(normalize_whitespace(bullet_match.group(1)))
                continue

            date_range, leftover, is_current = self._extract_date_range(line)
            if date_range is not None:
                if current is not None:
                    entries.append(current)
                header_parts = [*pending_header_lines, leftover] if leftover else list(pending_header_lines)
                pending_header_lines.clear()
                combined_header = " | ".join(part for part in header_parts if part.strip())
                title, company = _split_title_company(combined_header)
                duration = date_range.duration_months(ref)
                current = ExperienceEntry(
                    title=title,
                    company=company,
                    start_date=date_range.start,
                    end_date=date_range.end,
                    is_current=is_current,
                    duration_months=duration,
                    raw_header=line,
                )
            elif current is None or len(current.bullets) > 0:
                pending_header_lines.append(line)
                if len(pending_header_lines) > 2:
                    pending_header_lines.pop(0)
            else:
                if current.company == "Unknown Company":
                    current.company = line
                else:
                    current.bullets.append(normalize_whitespace(line))

        if current is not None:
            entries.append(current)
        return sorted(
            entries,
            key=lambda e: (e.start_date or date.min, e.end_date or ref),
            reverse=True,
        )

    def summarize(self, entries: Sequence[ExperienceEntry]) -> TimelineSummary:
        """Compute aggregate career tenure metrics across parsed roles."""
        ref = self._reference_date or date.today()
        ranges = [DateRange(e.start_date, e.end_date) for e in entries if e.start_date is not None]
        unique_months = total_unique_months(ranges, ref)
        durations = [r.duration_months(ref) for r in ranges]
        avg_tenure = sum(durations) / len(durations) if durations else 0.0
        longest = max(durations, default=0)

        overlaps = 0
        sorted_ranges = sorted(ranges)
        for idx, span in enumerate(sorted_ranges):
            for other in sorted_ranges[idx + 1 :]:
                if span.overlaps(other, ref):
                    overlaps += 1

        gaps = gap_ranges(ranges, min_gap_months=4, reference_date=ref)
        short_roles = sum(1 for d in durations if d < 12)
        frequent_transitions = len(durations) >= 3 and short_roles / len(durations) >= 0.6

        return TimelineSummary(
            total_months=unique_months,
            total_years=round(unique_months / 12.0, 2),
            role_count=len(entries),
            average_tenure_months=round(avg_tenure, 1),
            longest_tenure_months=longest,
            overlapping_roles=overlaps,
            gaps=gaps,
            frequent_transitions=frequent_transitions,
        )
