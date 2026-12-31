"""Compensation band compatibility checking and currency normalization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class CompAlignment(str, Enum):
    """Categorical relationship between candidate expectations and role budget."""

    BELOW_BAND = "below_band"
    IN_BAND = "in_band"
    STRETCH_ABOVE = "stretch_above"
    OVER_BUDGET = "over_budget"
    UNSPECIFIED = "unspecified"


DEFAULT_USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.74,
    "AUD": 0.66,
    "INR": 0.012,
    "SGD": 0.75,
    "CHF": 1.13,
    "JPY": 0.0067,
}


def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
    usd_rates: Mapping[str, float] = DEFAULT_USD_RATES,
) -> float:
    """Convert an annual compensation amount between currencies via USD rates."""
    if amount < 0:
        raise ValueError("Compensation amount must be non-negative.")
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src == dst:
        return float(amount)
    if src not in usd_rates:
        raise ValueError(f"Unknown source currency: {src}")
    if dst not in usd_rates:
        raise ValueError(f"Unknown target currency: {dst}")
    usd_value = amount * usd_rates[src]
    return usd_value / usd_rates[dst]


@dataclass(frozen=True)
class CompBand:
    """Approved annual compensation range for a job requisition."""

    min_base: float
    max_base: float
    currency: str = "USD"
    target_bonus_pct: float = 0.0
    annual_equity: float = 0.0

    def __post_init__(self) -> None:
        if self.min_base < 0 or self.max_base < self.min_base:
            raise ValueError("CompBand requires 0 <= min_base <= max_base.")
        if self.target_bonus_pct < 0 or self.annual_equity < 0:
            raise ValueError("Bonus percentage and equity must be non-negative.")

    def total_min(self) -> float:
        return self.min_base * (1.0 + self.target_bonus_pct / 100.0) + self.annual_equity

    def total_max(self) -> float:
        return self.max_base * (1.0 + self.target_bonus_pct / 100.0) + self.annual_equity


@dataclass(frozen=True)
class CandidateCompExpectation:
    """Candidate target compensation expectations."""

    min_base: float | None = None
    target_base: float | None = None
    currency: str = "USD"
    includes_equity: bool = False
    flexible: bool = True


@dataclass(frozen=True)
class CompFitResult:
    """Structured compensation alignment evaluation."""

    score: float
    alignment: CompAlignment
    compatible: bool
    band_position_ratio: float | None
    overage_pct: float
    normalized_candidate_min: float | None
    normalized_candidate_target: float | None
    currency: str
    negotiation_note: str


def evaluate_comp_fit(
    expectation: CandidateCompExpectation,
    band: CompBand,
    stretch_pct: float = 12.0,
    usd_rates: Mapping[str, float] = DEFAULT_USD_RATES,
) -> CompFitResult:
    """Evaluate compatibility between candidate comp expectations and a role band."""
    if expectation.min_base is None and expectation.target_base is None:
        return CompFitResult(
            score=0.75,
            alignment=CompAlignment.UNSPECIFIED,
            compatible=True,
            band_position_ratio=None,
            overage_pct=0.0,
            normalized_candidate_min=None,
            normalized_candidate_target=None,
            currency=band.currency.upper(),
            negotiation_note="Candidate compensation expectations not provided; confirm on screen.",
        )

    raw_min = expectation.min_base if expectation.min_base is not None else expectation.target_base
    raw_target = expectation.target_base if expectation.target_base is not None else raw_min
    assert raw_min is not None and raw_target is not None

    norm_min = convert_currency(raw_min, expectation.currency, band.currency, usd_rates)
    norm_target = convert_currency(raw_target, expectation.currency, band.currency, usd_rates)
    if norm_target < norm_min:
        norm_target = norm_min

    low = band.total_min() if expectation.includes_equity else band.min_base
    high = band.total_max() if expectation.includes_equity else band.max_base
    span = max(high - low, 1.0)
    pos_ratio = round((norm_target - low) / span, 4)

    overage_amount = max(0.0, norm_min - high)
    overage_pct = round((overage_amount / max(high, 1.0)) * 100.0, 2)

    if norm_target < low * 0.9:
        alignment = CompAlignment.BELOW_BAND
        score = 0.88
        compatible = True
        note = (
            f"Target {norm_target:,.0f} {band.currency} sits below band floor "
            f"({low:,.0f}); align offer fairly to market level."
        )
    elif norm_min <= high and norm_target <= high:
        alignment = CompAlignment.IN_BAND
        centrality = abs(pos_ratio - 0.55)
        score = round(max(0.85, 1.0 - centrality * 0.18), 4)
        compatible = True
        note = f"Expectation fits within approved {low:,.0f}-{high:,.0f} {band.currency} band."
    elif overage_pct <= stretch_pct or (norm_min <= high and norm_target <= high * (1.0 + stretch_pct / 100.0)):
        alignment = CompAlignment.STRETCH_ABOVE
        effective_over = max(overage_pct, ((norm_target - high) / max(high, 1.0)) * 100.0)
        penalty = (effective_over / max(stretch_pct, 1.0)) * 0.25
        score = round(max(0.55, 0.82 - penalty + (0.05 if expectation.flexible else 0.0)), 4)
        compatible = expectation.flexible or overage_pct <= stretch_pct
        note = (
            f"Slightly above band ceiling ({high:,.0f} {band.currency}); "
            "consider equity mix, sign-on bonus, or leveling review."
        )
    else:
        alignment = CompAlignment.OVER_BUDGET
        decay = min(0.5, (overage_pct - stretch_pct) / 60.0)
        score = round(max(0.05, 0.45 - decay), 4)
        compatible = False
        note = (
            f"Minimum {norm_min:,.0f} {band.currency} exceeds band ceiling "
            f"by {overage_pct:.1f}% (above {stretch_pct:.1f}% stretch cap)."
        )

    return CompFitResult(
        score=score,
        alignment=alignment,
        compatible=compatible,
        band_position_ratio=pos_ratio,
        overage_pct=overage_pct,
        normalized_candidate_min=round(norm_min, 2),
        normalized_candidate_target=round(norm_target, 2),
        currency=band.currency.upper(),
        negotiation_note=note,
    )
