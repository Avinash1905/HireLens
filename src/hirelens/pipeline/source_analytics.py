"""Recruiting source-channel efficiency, yield, and quality analytics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from .base import Application, ApplicationStage

_INTERVIEW_STAGES = frozenset(
    {
        ApplicationStage.PHONE_SCREEN,
        ApplicationStage.TECHNICAL,
        ApplicationStage.ONSITE,
        ApplicationStage.OFFER,
        ApplicationStage.HIRED,
    }
)

_OFFER_STAGES = frozenset({ApplicationStage.OFFER, ApplicationStage.HIRED})


@dataclass(frozen=True)
class SourceChannelMetrics:
    """Quality, conversion, and ROI statistics for a single candidate source."""

    source: str
    applications: int
    interviewed: int
    offers: int
    hires: int
    withdrawn: int
    interview_rate: float
    offer_rate: float
    hire_rate: float
    average_score: float | None
    total_spend: float
    cost_per_hire: float | None
    quality_index: float

    def to_dict(self) -> dict[str, object]:
        """Serialize source channel metrics to a plain dictionary."""
        return {
            "source": self.source,
            "applications": self.applications,
            "interviewed": self.interviewed,
            "offers": self.offers,
            "hires": self.hires,
            "withdrawn": self.withdrawn,
            "interview_rate": round(self.interview_rate, 4),
            "offer_rate": round(self.offer_rate, 4),
            "hire_rate": round(self.hire_rate, 4),
            "average_score": round(self.average_score, 4) if self.average_score is not None else None,
            "total_spend": round(self.total_spend, 2),
            "cost_per_hire": round(self.cost_per_hire, 2) if self.cost_per_hire is not None else None,
            "quality_index": round(self.quality_index, 4),
        }


def _reached_any(app: Application, targets: frozenset[ApplicationStage]) -> bool:
    if app.stage in targets:
        return True
    return any(ev.to_stage in targets or ev.from_stage in targets for ev in app.history)


class SourceAnalyticsEngine:
    """Ranks recruiting channels by conversion yield, score quality, and spend ROI."""

    def __init__(
        self,
        spend_by_source: Mapping[str, float] | None = None,
        score_key: str = "score",
    ) -> None:
        self.spend_by_source: dict[str, float] = {
            k.strip().lower(): float(v) for k, v in (spend_by_source or {}).items()
        }
        self.score_key = score_key

    def analyze(self, applications: Sequence[Application]) -> list[SourceChannelMetrics]:
        """Compute quality metrics per normalized source channel, sorted by quality_index."""
        grouped: dict[str, list[Application]] = defaultdict(list)
        for app in applications:
            key = app.source.strip().lower() or "unknown"
            grouped[key].append(app)

        results: list[SourceChannelMetrics] = []
        for source, apps in grouped.items():
            total = len(apps)
            interviewed = sum(1 for a in apps if _reached_any(a, _INTERVIEW_STAGES))
            offers = sum(1 for a in apps if _reached_any(a, _OFFER_STAGES))
            hires = sum(1 for a in apps if a.stage is ApplicationStage.HIRED)
            withdrawn = sum(1 for a in apps if a.stage is ApplicationStage.WITHDRAWN)

            scores = [
                float(a.metadata[self.score_key])
                for a in apps
                if self.score_key in a.metadata
                and isinstance(a.metadata[self.score_key], (int, float))
                and not isinstance(a.metadata[self.score_key], bool)
            ]
            avg_score = sum(scores) / len(scores) if scores else None
            spend = self.spend_by_source.get(source, 0.0)
            cph = (spend / hires) if hires > 0 and spend > 0.0 else None

            interview_rate = interviewed / total
            offer_rate = offers / total
            hire_rate = hires / total
            score_component = avg_score if avg_score is not None else 0.5
            withdrawal_penalty = min(0.25, (withdrawn / total) * 0.5)
            # Weighted composite in [0, 1] favoring hires, interview quality, and low withdrawals
            quality_index = max(
                0.0,
                min(
                    1.0,
                    (0.45 * min(1.0, hire_rate * 5.0))
                    + (0.30 * interview_rate)
                    + (0.25 * max(0.0, min(1.0, score_component)))
                    - withdrawal_penalty,
                ),
            )

            results.append(
                SourceChannelMetrics(
                    source=source,
                    applications=total,
                    interviewed=interviewed,
                    offers=offers,
                    hires=hires,
                    withdrawn=withdrawn,
                    interview_rate=interview_rate,
                    offer_rate=offer_rate,
                    hire_rate=hire_rate,
                    average_score=avg_score,
                    total_spend=spend,
                    cost_per_hire=cph,
                    quality_index=quality_index,
                )
            )

        results.sort(key=lambda m: (m.quality_index, m.hires, m.interview_rate), reverse=True)
        return results

    def recommend_reallocation(
        self,
        applications: Sequence[Application],
        min_applications: int = 5,
    ) -> dict[str, object]:
        """Identify top-performing and underperforming channels for budget review."""
        metrics = [m for m in self.analyze(applications) if m.applications >= min_applications]
        if not metrics:
            return {"invest": [], "review": [], "channels": []}
        invest = [m.source for m in metrics if m.quality_index >= 0.55]
        review = [m.source for m in metrics if m.quality_index < 0.30]
        return {
            "invest": invest,
            "review": review,
            "top_source": metrics[0].source,
            "channels": [m.to_dict() for m in metrics],
        }
