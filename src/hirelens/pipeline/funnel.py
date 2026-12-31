"""Recruiting funnel conversion, pass-through, and drop-off analytics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .base import Application, ApplicationStage

DEFAULT_FUNNEL_ORDER: tuple[ApplicationStage, ...] = (
    ApplicationStage.APPLIED,
    ApplicationStage.SCREENING,
    ApplicationStage.PHONE_SCREEN,
    ApplicationStage.TECHNICAL,
    ApplicationStage.ONSITE,
    ApplicationStage.OFFER,
    ApplicationStage.HIRED,
)


@dataclass(frozen=True)
class StageFunnelMetrics:
    """Conversion and attrition statistics for a single pipeline stage."""

    stage: ApplicationStage
    entered_count: int
    advanced_count: int
    rejected_count: int
    withdrawn_count: int
    active_count: int
    step_conversion_rate: float
    cumulative_conversion_rate: float
    drop_off_rate: float

    def to_dict(self) -> dict[str, object]:
        """Serialize stage funnel metrics to a plain dictionary."""
        return {
            "stage": self.stage.value,
            "entered_count": self.entered_count,
            "advanced_count": self.advanced_count,
            "rejected_count": self.rejected_count,
            "withdrawn_count": self.withdrawn_count,
            "active_count": self.active_count,
            "step_conversion_rate": round(self.step_conversion_rate, 4),
            "cumulative_conversion_rate": round(self.cumulative_conversion_rate, 4),
            "drop_off_rate": round(self.drop_off_rate, 4),
        }


@dataclass(frozen=True)
class FunnelReport:
    """Full recruiting funnel report including overall yield and bottleneck stage."""

    total_applications: int
    total_hired: int
    overall_yield_rate: float
    stages: tuple[StageFunnelMetrics, ...]
    bottleneck_stage: ApplicationStage | None
    rejection_reasons: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "total_applications": self.total_applications,
            "total_hired": self.total_hired,
            "overall_yield_rate": round(self.overall_yield_rate, 4),
            "bottleneck_stage": self.bottleneck_stage.value if self.bottleneck_stage else None,
            "stages": [s.to_dict() for s in self.stages],
            "rejection_reasons": dict(self.rejection_reasons),
        }


def _stages_visited(application: Application) -> set[ApplicationStage]:
    visited = {ApplicationStage.APPLIED, application.stage}
    for event in application.history:
        visited.add(event.from_stage)
        visited.add(event.to_stage)
    return visited


class FunnelAnalyzer:
    """Computes step conversion, cumulative pass-through, and bottleneck stages."""

    def __init__(self, stage_order: Sequence[ApplicationStage] | None = None) -> None:
        self.stage_order: tuple[ApplicationStage, ...] = tuple(
            stage_order if stage_order is not None else DEFAULT_FUNNEL_ORDER
        )
        if len(self.stage_order) < 2:
            raise ValueError("stage_order must include at least two stages")
        self._rank: dict[ApplicationStage, int] = {
            stage: idx for idx, stage in enumerate(self.stage_order)
        }

    def analyze(self, applications: Sequence[Application]) -> FunnelReport:
        """Analyze a cohort of Application records and return a FunnelReport."""
        total = len(applications)
        if total == 0:
            return FunnelReport(
                total_applications=0,
                total_hired=0,
                overall_yield_rate=0.0,
                stages=(),
                bottleneck_stage=None,
                rejection_reasons={},
            )

        entered: Counter[ApplicationStage] = Counter()
        advanced: Counter[ApplicationStage] = Counter()
        rejected: Counter[ApplicationStage] = Counter()
        withdrawn: Counter[ApplicationStage] = Counter()
        active: Counter[ApplicationStage] = Counter()
        reasons: Counter[str] = Counter()

        for app in applications:
            visited = _stages_visited(app)
            max_rank = max((self._rank[s] for s in visited if s in self._rank), default=0)
            for idx, stage in enumerate(self.stage_order):
                if idx <= max_rank:
                    entered[stage] += 1
                    if idx < max_rank:
                        advanced[stage] += 1

            exit_stage = self.stage_order[max_rank]
            if app.stage is ApplicationStage.REJECTED:
                rejected[exit_stage] += 1
                if app.history:
                    reason = app.history[-1].reason.strip() or "unspecified"
                    reasons[reason] += 1
            elif app.stage is ApplicationStage.WITHDRAWN:
                withdrawn[exit_stage] += 1
            elif app.stage is not ApplicationStage.HIRED:
                active[exit_stage] += 1

        stage_metrics: list[StageFunnelMetrics] = []
        bottleneck: ApplicationStage | None = None
        highest_drop = -1.0

        for idx, stage in enumerate(self.stage_order):
            ent = entered[stage]
            adv = advanced[stage]
            rej = rejected[stage]
            wdr = withdrawn[stage]
            act = active[stage]
            is_last = idx == len(self.stage_order) - 1
            step_conv = 1.0 if is_last else (adv / ent if ent > 0 else 0.0)
            cum_conv = ent / total if total > 0 else 0.0
            drop_rate = 0.0 if is_last else ((rej + wdr) / ent if ent > 0 else 0.0)
            if not is_last and ent > 0 and drop_rate > highest_drop:
                highest_drop = drop_rate
                bottleneck = stage

            stage_metrics.append(
                StageFunnelMetrics(
                    stage=stage,
                    entered_count=ent,
                    advanced_count=adv,
                    rejected_count=rej,
                    withdrawn_count=wdr,
                    active_count=act,
                    step_conversion_rate=step_conv,
                    cumulative_conversion_rate=cum_conv,
                    drop_off_rate=drop_rate,
                )
            )

        total_hired = sum(1 for app in applications if app.stage is ApplicationStage.HIRED)
        return FunnelReport(
            total_applications=total,
            total_hired=total_hired,
            overall_yield_rate=total_hired / total,
            stages=tuple(stage_metrics),
            bottleneck_stage=bottleneck,
            rejection_reasons=dict(reasons.most_common()),
        )

    def compare_cohorts(
        self,
        baseline: Sequence[Application],
        current: Sequence[Application],
    ) -> dict[str, object]:
        """Compute conversion rate deltas between two recruiting cohorts."""
        b_report = self.analyze(baseline)
        c_report = self.analyze(current)
        b_map = {s.stage: s for s in b_report.stages}
        c_map = {s.stage: s for s in c_report.stages}
        deltas: dict[str, float] = {}
        for stage in self.stage_order[:-1]:
            if stage in b_map and stage in c_map:
                deltas[stage.value] = round(
                    c_map[stage].step_conversion_rate - b_map[stage].step_conversion_rate, 4
                )
        return {
            "yield_delta": round(c_report.overall_yield_rate - b_report.overall_yield_rate, 4),
            "stage_conversion_deltas": deltas,
            "baseline_bottleneck": b_report.bottleneck_stage.value if b_report.bottleneck_stage else None,
            "current_bottleneck": c_report.bottleneck_stage.value if c_report.bottleneck_stage else None,
        }
