"""Location, work-mode, and timezone compatibility scoring for HireLens."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class WorkMode(str, Enum):
    """Supported workplace arrangements for roles and candidates."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


def _norm_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def parse_utc_offset(tz_spec: str) -> float:
    """Parse a timezone offset such as 'UTC-5', 'GMT+5:30', or '+02:00' into hours."""
    raw = tz_spec.strip().upper()
    if raw in {"UTC", "GMT", "Z"}:
        return 0.0
    match = re.fullmatch(r"(?:UTC|GMT)?\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?", raw)
    if not match:
        raise ValueError(f"Unsupported timezone offset format: {tz_spec!r}")
    sign = 1.0 if match.group(1) == "+" else -1.0
    hours = int(match.group(2))
    minutes = int(match.group(3) or "0")
    if hours > 14 or minutes >= 60:
        raise ValueError(f"Timezone offset out of range: {tz_spec!r}")
    return sign * (hours + minutes / 60.0)


def compute_working_hour_overlap(
    offset_a: float,
    offset_b: float,
    work_start: float = 9.0,
    work_end: float = 17.0,
) -> float:
    """Return overlapping business hours per day in UTC between two UTC offsets."""
    if work_end <= work_start:
        raise ValueError("work_end must be greater than work_start")
    a_start, a_end = work_start - offset_a, work_end - offset_a
    b_start, b_end = work_start - offset_b, work_end - offset_b
    total_overlap = 0.0
    for shift in (-24.0, 0.0, 24.0):
        lo = max(a_start, b_start + shift)
        hi = min(a_end, b_end + shift)
        if hi > lo:
            total_overlap += hi - lo
    return round(min(total_overlap, work_end - work_start), 2)


@dataclass(frozen=True)
class LocationPreference:
    """Candidate location, work-mode preference, and authorization details."""

    city: str
    country: str
    utc_offset: float
    preferred_modes: tuple[WorkMode, ...] = (WorkMode.REMOTE, WorkMode.HYBRID)
    willing_to_relocate: bool = False
    max_tz_diff_hours: float = 6.0


@dataclass(frozen=True)
class RoleLocationPolicy:
    """Job location, work-mode policy, and collaboration window constraints."""

    city: str
    country: str
    utc_offset: float
    mode: WorkMode = WorkMode.HYBRID
    allowed_countries: tuple[str, ...] = ()
    min_overlap_hours: float = 4.0
    relocation_supported: bool = False
    max_commute_same_city_bonus: float = 0.05


@dataclass(frozen=True)
class LocationFitResult:
    """Result of matching a candidate's location profile to a role policy."""

    score: float
    compatible: bool
    mode_match: bool
    same_city: bool
    same_country: bool
    country_authorized: bool
    overlap_hours: float
    relocation_required: bool
    reasons: tuple[str, ...]


def evaluate_location_fit(
    candidate: LocationPreference,
    role: RoleLocationPolicy,
) -> LocationFitResult:
    """Score location, remote-policy, and timezone fit on a [0.0, 1.0] scale."""
    reasons: list[str] = []
    same_city = (
        _norm_token(candidate.city) == _norm_token(role.city)
        and _norm_token(candidate.country) == _norm_token(role.country)
    )
    cand_country = _norm_token(candidate.country)
    same_country = cand_country == _norm_token(role.country)
    allowed = {_norm_token(c) for c in role.allowed_countries}
    country_authorized = not allowed or cand_country in allowed or (
        candidate.willing_to_relocate and same_country
    )
    if not allowed and role.mode != WorkMode.REMOTE:
        country_authorized = same_country or candidate.willing_to_relocate

    mode_match = role.mode in candidate.preferred_modes
    tz_diff = abs(candidate.utc_offset - role.utc_offset)
    overlap_hours = compute_working_hour_overlap(candidate.utc_offset, role.utc_offset)
    relocation_required = False

    if role.mode == WorkMode.REMOTE:
        base_score = 0.85 if mode_match else 0.65
        reasons.append(
            "Candidate accepts remote work." if mode_match else "Role is remote; outside preferred mode."
        )
        if not country_authorized:
            base_score *= 0.25
            reasons.append(f"Country '{candidate.country}' is outside allowed remote regions.")
        if overlap_hours >= role.min_overlap_hours:
            base_score += 0.15
            reasons.append(f"Strong timezone overlap ({overlap_hours:.1f}h >= {role.min_overlap_hours:.1f}h).")
        else:
            deficit = max(0.0, role.min_overlap_hours - overlap_hours)
            penalty = min(0.45, deficit * 0.1)
            base_score -= penalty
            reasons.append(
                f"Limited timezone overlap ({overlap_hours:.1f}h < {role.min_overlap_hours:.1f}h required)."
            )
        if tz_diff > candidate.max_tz_diff_hours:
            base_score -= 0.1
            reasons.append(f"Timezone delta ({tz_diff:.1f}h) exceeds candidate preference.")
        if same_city:
            base_score = min(1.0, base_score + role.max_commute_same_city_bonus)
        score = round(max(0.0, min(1.0, base_score)), 4)
        compatible = country_authorized and overlap_hours >= max(1.0, role.min_overlap_hours - 2.0)
    else:
        if same_city:
            base_score = 1.0 if mode_match else 0.8
            reasons.append(f"Candidate is local to {role.city}, {role.country}.")
            compatible = True
        elif candidate.willing_to_relocate:
            relocation_required = True
            base_score = 0.72 if role.relocation_supported else 0.52
            if not mode_match:
                base_score -= 0.15
            reasons.append(
                "Relocation required and supported by role."
                if role.relocation_supported
                else "Relocation required (no explicit relocation package)."
            )
            compatible = country_authorized
        else:
            base_score = 0.15
            reasons.append(f"Role requires {role.mode.value} presence in {role.city} without relocation.")
            compatible = False
        if not country_authorized:
            base_score = min(base_score, 0.15)
            compatible = False
            reasons.append(f"Location '{candidate.country}' requires authorization or relocation.")
        score = round(max(0.0, min(1.0, base_score)), 4)

    return LocationFitResult(
        score=score,
        compatible=compatible,
        mode_match=mode_match,
        same_city=same_city,
        same_country=same_country,
        country_authorized=country_authorized,
        overlap_hours=overlap_hours,
        relocation_required=relocation_required,
        reasons=tuple(reasons),
    )
