"""Compensation band, equity valuation, and vesting offer estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SalaryBand:
    """Market compensation band for a specific role family and level."""

    role_family: str
    level: str
    base_min: float
    base_mid: float
    base_max: float
    target_bonus_pct: float = 0.0
    equity_grant_usd: float = 0.0
    vesting_years: int = 4

    def __post_init__(self) -> None:
        if not (0.0 <= self.base_min <= self.base_mid <= self.base_max):
            raise ValueError("Band must satisfy 0 <= base_min <= base_mid <= base_max")
        if self.vesting_years < 1:
            raise ValueError("vesting_years must be at least 1")


@dataclass(frozen=True)
class OfferEstimate:
    """Computed candidate compensation package with compa-ratio and vesting."""

    role_family: str
    level: str
    location: str
    geo_multiplier: float
    annual_base: float
    annual_bonus: float
    total_equity_usd: float
    annual_equity_usd: float
    signing_bonus: float
    compa_ratio: float
    total_first_year_comp: float
    vesting_schedule: dict[int, float]
    band_position: str
    needs_approval: bool

    @property
    def total_target_annual_comp(self) -> float:
        """Steady-state annual total compensation (base + bonus + annual equity)."""
        return self.annual_base + self.annual_bonus + self.annual_equity_usd

    def to_dict(self) -> dict[str, object]:
        """Serialize offer estimate to a JSON-compatible dictionary."""
        return {
            "role_family": self.role_family,
            "level": self.level,
            "location": self.location,
            "geo_multiplier": round(self.geo_multiplier, 3),
            "annual_base": round(self.annual_base, 2),
            "annual_bonus": round(self.annual_bonus, 2),
            "total_equity_usd": round(self.total_equity_usd, 2),
            "annual_equity_usd": round(self.annual_equity_usd, 2),
            "signing_bonus": round(self.signing_bonus, 2),
            "compa_ratio": round(self.compa_ratio, 4),
            "total_target_annual_comp": round(self.total_target_annual_comp, 2),
            "total_first_year_comp": round(self.total_first_year_comp, 2),
            "vesting_schedule": {str(k): round(v, 2) for k, v in self.vesting_schedule.items()},
            "band_position": self.band_position,
            "needs_approval": self.needs_approval,
        }


DEFAULT_GEO_MULTIPLIERS: dict[str, float] = {
    "sf_bay_area": 1.00,
    "nyc": 1.00,
    "seattle": 0.96,
    "boston": 0.94,
    "austin": 0.88,
    "chicago": 0.88,
    "denver": 0.87,
    "remote_us_tier2": 0.85,
    "london": 0.82,
    "toronto": 0.78,
}


DEFAULT_BANDS: tuple[SalaryBand, ...] = (
    SalaryBand("engineering", "L3", 115_000, 132_000, 148_000, 0.10, 80_000),
    SalaryBand("engineering", "L4", 145_000, 168_000, 190_000, 0.12, 160_000),
    SalaryBand("engineering", "L5", 180_000, 208_000, 235_000, 0.15, 320_000),
    SalaryBand("engineering", "L6", 220_000, 255_000, 290_000, 0.20, 560_000),
    SalaryBand("data_science", "L4", 140_000, 160_000, 182_000, 0.12, 140_000),
    SalaryBand("data_science", "L5", 172_000, 198_000, 224_000, 0.15, 280_000),
    SalaryBand("product", "L4", 142_000, 162_000, 184_000, 0.15, 140_000),
    SalaryBand("product", "L5", 176_000, 202_000, 230_000, 0.18, 280_000),
)


class OfferEstimator:
    """Computes equitable, band-aligned offers with location adjustments and vesting."""

    def __init__(
        self,
        bands: tuple[SalaryBand, ...] | None = None,
        geo_multipliers: Mapping[str, float] | None = None,
        approval_compa_threshold: float = 1.05,
        vesting_weights: tuple[float, ...] | None = None,
    ) -> None:
        band_list = bands if bands is not None else DEFAULT_BANDS
        self._bands: dict[tuple[str, str], SalaryBand] = {
            (b.role_family.lower(), b.level.upper()): b for b in band_list
        }
        self._geo: dict[str, float] = {
            k.lower(): float(v) for k, v in (geo_multipliers or DEFAULT_GEO_MULTIPLIERS).items()
        }
        self.approval_compa_threshold = approval_compa_threshold
        self.vesting_weights = vesting_weights

    def get_band(self, role_family: str, level: str) -> SalaryBand:
        """Retrieve a configured SalaryBand or raise KeyError."""
        key = (role_family.lower(), level.upper())
        if key not in self._bands:
            raise KeyError(f"Unknown salary band: {role_family}/{level}")
        return self._bands[key]

    def estimate(
        self,
        role_family: str,
        level: str,
        location: str,
        percentile: float = 0.50,
        signing_bonus: float = 0.0,
        equity_multiplier: float = 1.0,
        share_price_override: float | None = None,
    ) -> OfferEstimate:
        """Estimate a complete compensation package at the given band percentile."""
        if not (0.0 <= percentile <= 1.0):
            raise ValueError(f"percentile must be in [0, 1], got {percentile}")
        if equity_multiplier < 0.0:
            raise ValueError("equity_multiplier must be non-negative")
        if signing_bonus < 0.0:
            raise ValueError("signing_bonus must be non-negative")

        band = self.get_band(role_family, level)
        geo = self._geo.get(location.lower(), 1.0)
        adj_min = band.base_min * geo
        adj_mid = band.base_mid * geo
        adj_max = band.base_max * geo

        if percentile <= 0.5:
            frac = percentile / 0.5
            annual_base = adj_min + (adj_mid - adj_min) * frac
        else:
            frac = (percentile - 0.5) / 0.5
            annual_base = adj_mid + (adj_max - adj_mid) * frac

        annual_base = round(annual_base / 500.0) * 500.0
        annual_bonus = annual_base * band.target_bonus_pct
        total_equity = band.equity_grant_usd * equity_multiplier
        if share_price_override is not None and share_price_override > 0:
            shares = round(total_equity / share_price_override)
            total_equity = shares * share_price_override

        weights = self._resolve_vesting_weights(band.vesting_years)
        schedule = {year + 1: total_equity * w for year, w in enumerate(weights)}
        annual_equity = total_equity / band.vesting_years
        compa_ratio = annual_base / adj_mid if adj_mid > 0 else 1.0
        first_year = annual_base + annual_bonus + schedule.get(1, annual_equity) + signing_bonus

        if compa_ratio < 0.92:
            position = "below_target"
        elif compa_ratio <= 1.05:
            position = "within_band"
        else:
            position = "above_target"

        return OfferEstimate(
            role_family=band.role_family,
            level=band.level,
            location=location,
            geo_multiplier=geo,
            annual_base=annual_base,
            annual_bonus=annual_bonus,
            total_equity_usd=total_equity,
            annual_equity_usd=annual_equity,
            signing_bonus=signing_bonus,
            compa_ratio=compa_ratio,
            total_first_year_comp=first_year,
            vesting_schedule=schedule,
            band_position=position,
            needs_approval=compa_ratio > self.approval_compa_threshold or signing_bonus >= 25_000,
        )

    def _resolve_vesting_weights(self, years: int) -> tuple[float, ...]:
        if self.vesting_weights and len(self.vesting_weights) == years:
            total = sum(self.vesting_weights)
            return tuple(w / total for w in self.vesting_weights)
        return tuple(1.0 / years for _ in range(years))
