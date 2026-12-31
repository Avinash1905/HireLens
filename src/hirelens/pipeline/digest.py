"""Weekly executive hiring digest generator combining funnel, SLA, and source metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

from .base import Application, ApplicationStage
from .funnel import FunnelAnalyzer
from .sla import SLATracker
from .source_analytics import SourceAnalyticsEngine


@dataclass(frozen=True)
class WeeklyDigest:
    """Structured snapshot of recruiting health for a reporting window."""

    period_start: datetime
    period_end: datetime
    new_applications: int
    stage_advancements: int
    offers_extended: int
    hires_closed: int
    withdrawals: int
    active_pipeline: int
    sla_breach_count: int
    median_time_to_hire_days: float
    bottleneck_stage: str | None
    top_sources: tuple[tuple[str, int], ...]
    highlights: tuple[str, ...]
    action_items: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize digest into a JSON-compatible dictionary."""
        return {
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "new_applications": self.new_applications,
            "stage_advancements": self.stage_advancements,
            "offers_extended": self.offers_extended,
            "hires_closed": self.hires_closed,
            "withdrawals": self.withdrawals,
            "active_pipeline": self.active_pipeline,
            "sla_breach_count": self.sla_breach_count,
            "median_time_to_hire_days": round(self.median_time_to_hire_days, 2),
            "bottleneck_stage": self.bottleneck_stage,
            "top_sources": [{"source": s, "count": c} for s, c in self.top_sources],
            "highlights": list(self.highlights),
            "action_items": list(self.action_items),
        }

    def to_markdown(self) -> str:
        """Render the weekly digest as clean markdown for email or Slack."""
        lines = [
            f"## Weekly Hiring Digest ({self.period_start.date().isoformat()} to {self.period_end.date().isoformat()})",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| New Applications | {self.new_applications} |",
            f"| Stage Advancements | {self.stage_advancements} |",
            f"| Offers Extended | {self.offers_extended} |",
            f"| Hires Closed | {self.hires_closed} |",
            f"| Withdrawals | {self.withdrawals} |",
            f"| Active Pipeline | {self.active_pipeline} |",
            f"| Active SLA Breaches | {self.sla_breach_count} |",
            f"| Median Time-to-Hire (days) | {self.median_time_to_hire_days:.1f} |",
        ]
        if self.bottleneck_stage:
            lines.append(f"\n**Bottleneck Stage:** `{self.bottleneck_stage}`")
        if self.top_sources:
            src_str = ", ".join(f"{name} ({count})" for name, count in self.top_sources)
            lines.append(f"**Top Sources:** {src_str}")
        if self.highlights:
            lines.append("\n### Highlights")
            lines.extend(f"- {item}" for item in self.highlights)
        if self.action_items:
            lines.append("\n### Action Items")
            lines.extend(f"- {item}" for item in self.action_items)
        return "\n".join(lines)


class WeeklyDigestGenerator:
    """Aggregates pipeline activity over a rolling window into a WeeklyDigest."""

    def __init__(
        self,
        funnel_analyzer: FunnelAnalyzer | None = None,
        sla_tracker: SLATracker | None = None,
        source_engine: SourceAnalyticsEngine | None = None,
    ) -> None:
        self.funnel_analyzer = funnel_analyzer or FunnelAnalyzer()
        self.sla_tracker = sla_tracker or SLATracker()
        self.source_engine = source_engine or SourceAnalyticsEngine()

    def generate(
        self,
        applications: Sequence[Application],
        period_end: datetime | None = None,
        window_days: int = 7,
    ) -> WeeklyDigest:
        """Build a WeeklyDigest covering [period_end - window_days, period_end]."""
        if window_days < 1:
            raise ValueError("window_days must be at least 1")
        end = period_end or datetime.now(timezone.utc)
        start = end - timedelta(days=window_days)

        new_apps = 0
        advancements = 0
        offers = 0
        hires = 0
        withdrawals = 0
        active_pipeline = 0
        source_counts: Counter[str] = Counter()

        for app in applications:
            if not app.is_terminal:
                active_pipeline += 1
            if start <= app.created_at <= end:
                new_apps += 1
                source_counts[app.source.strip().lower() or "unknown"] += 1
            for event in app.history:
                if not (start <= event.occurred_at <= end):
                    continue
                if event.to_stage is ApplicationStage.OFFER:
                    offers += 1
                elif event.to_stage is ApplicationStage.HIRED:
                    hires += 1
                elif event.to_stage is ApplicationStage.WITHDRAWN:
                    withdrawals += 1
                elif event.to_stage is not ApplicationStage.REJECTED:
                    advancements += 1

        funnel = self.funnel_analyzer.analyze(applications)
        sla = self.sla_tracker.report(applications, as_of=end)
        top_channel_metrics = self.source_engine.analyze(applications)
        bottleneck = funnel.bottleneck_stage.value if funnel.bottleneck_stage else None

        highlights: list[str] = []
        if hires > 0:
            highlights.append(f"Closed {hires} hire(s) during the past {window_days} days.")
        if offers > 0:
            highlights.append(f"Extended {offers} offer(s) across active requisitions.")
        if top_channel_metrics:
            highlights.append(
                f"Top quality source: '{top_channel_metrics[0].source}' "
                f"(quality index {top_channel_metrics[0].quality_index:.2f})."
            )

        action_items: list[str] = []
        if sla.active_breaches:
            action_items.append(
                f"Resolve {len(sla.active_breaches)} SLA breach(es); worst overdue is "
                f"{sla.active_breaches[0].overdue_hours:.1f}h in '{sla.active_breaches[0].stage.value}'."
            )
        if bottleneck:
            action_items.append(f"Review conversion drop-off at bottleneck stage '{bottleneck}'.")
        if withdrawals >= 3:
            action_items.append(f"Investigate elevated candidate withdrawals ({withdrawals} this window).")

        return WeeklyDigest(
            period_start=start,
            period_end=end,
            new_applications=new_apps,
            stage_advancements=advancements,
            offers_extended=offers,
            hires_closed=hires,
            withdrawals=withdrawals,
            active_pipeline=active_pipeline,
            sla_breach_count=len(sla.active_breaches),
            median_time_to_hire_days=sla.median_time_to_hire_days,
            bottleneck_stage=bottleneck,
            top_sources=tuple(source_counts.most_common(3)),
            highlights=tuple(highlights),
            action_items=tuple(action_items),
        )
