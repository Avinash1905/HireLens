"""Time-to-hire analytics and stage SLA breach tracking."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence

from .base import Application, ApplicationStage, TERMINAL_STAGES

DEFAULT_SLA_HOURS: dict[ApplicationStage, float] = {
    ApplicationStage.APPLIED: 48.0,
    ApplicationStage.SCREENING: 72.0,
    ApplicationStage.PHONE_SCREEN: 96.0,
    ApplicationStage.TECHNICAL: 120.0,
    ApplicationStage.ONSITE: 120.0,
    ApplicationStage.OFFER: 168.0,
}


@dataclass(frozen=True)
class SLABreach:
    """Active application exceeding its configured stage SLA duration."""

    application_id: str
    job_id: str
    stage: ApplicationStage
    elapsed_hours: float
    target_hours: float

    @property
    def overdue_hours(self) -> float:
        """Hours elapsed beyond the configured SLA target."""
        return max(0.0, self.elapsed_hours - self.target_hours)

    @property
    def severity(self) -> str:
        """Severity bucket based on ratio of elapsed time to SLA target."""
        ratio = self.elapsed_hours / self.target_hours if self.target_hours > 0 else 2.0
        if ratio >= 2.0:
            return "critical"
        if ratio >= 1.5:
            return "high"
        return "medium"

    def to_dict(self) -> dict[str, object]:
        """Serialize breach details into a JSON-compatible dictionary."""
        return {
            "application_id": self.application_id,
            "job_id": self.job_id,
            "stage": self.stage.value,
            "elapsed_hours": round(self.elapsed_hours, 2),
            "target_hours": round(self.target_hours, 2),
            "overdue_hours": round(self.overdue_hours, 2),
            "severity": self.severity,
        }


@dataclass(frozen=True)
class StageLatencySummary:
    """Aggregated dwell-time statistics for one pipeline stage."""

    stage: ApplicationStage
    sample_count: int
    mean_hours: float
    median_hours: float
    p90_hours: float
    sla_target_hours: float | None
    compliance_rate: float

    def to_dict(self) -> dict[str, object]:
        """Serialize stage latency summary."""
        return {
            "stage": self.stage.value,
            "sample_count": self.sample_count,
            "mean_hours": round(self.mean_hours, 2),
            "median_hours": round(self.median_hours, 2),
            "p90_hours": round(self.p90_hours, 2),
            "sla_target_hours": self.sla_target_hours,
            "compliance_rate": round(self.compliance_rate, 4),
        }


@dataclass(frozen=True)
class SLAReport:
    """Overall recruiting velocity and SLA compliance report."""

    hired_count: int
    median_time_to_hire_days: float
    p90_time_to_hire_days: float
    stage_summaries: tuple[StageLatencySummary, ...]
    active_breaches: tuple[SLABreach, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize SLA report."""
        return {
            "hired_count": self.hired_count,
            "median_time_to_hire_days": round(self.median_time_to_hire_days, 2),
            "p90_time_to_hire_days": round(self.p90_time_to_hire_days, 2),
            "breach_count": len(self.active_breaches),
            "stage_summaries": [s.to_dict() for s in self.stage_summaries],
            "active_breaches": [b.to_dict() for b in self.active_breaches],
        }


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * min(max(q, 0.0), 1.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


class SLATracker:
    """Computes stage dwell times, time-to-hire percentiles, and active SLA breaches."""

    def __init__(self, sla_hours: Mapping[ApplicationStage, float] | None = None) -> None:
        self.sla_hours: dict[ApplicationStage, float] = dict(
            sla_hours if sla_hours is not None else DEFAULT_SLA_HOURS
        )

    def _stage_durations(self, application: Application, as_of: datetime) -> list[tuple[ApplicationStage, float]]:
        durations: list[tuple[ApplicationStage, float]] = []
        current_stage = ApplicationStage.APPLIED
        entered_at = application.created_at
        for event in sorted(application.history, key=lambda e: e.occurred_at):
            hours = max(0.0, (event.occurred_at - entered_at).total_seconds() / 3600.0)
            durations.append((event.from_stage, hours))
            current_stage = event.to_stage
            entered_at = event.occurred_at

        if current_stage not in TERMINAL_STAGES:
            hours = max(0.0, (as_of - entered_at).total_seconds() / 3600.0)
            durations.append((current_stage, hours))
        return durations

    def find_breaches(
        self,
        applications: Sequence[Application],
        as_of: datetime | None = None,
    ) -> list[SLABreach]:
        """Return all active applications currently exceeding their stage SLA."""
        now = as_of or datetime.now(timezone.utc)
        breaches: list[SLABreach] = []
        for app in applications:
            if app.is_terminal:
                continue
            target = self.sla_hours.get(app.stage)
            if target is None:
                continue
            entered = app.stage_entered_at(app.stage)
            elapsed = max(0.0, (now - entered).total_seconds() / 3600.0)
            if elapsed > target:
                breaches.append(
                    SLABreach(
                        application_id=app.application_id,
                        job_id=app.job_id,
                        stage=app.stage,
                        elapsed_hours=elapsed,
                        target_hours=target,
                    )
                )
        breaches.sort(key=lambda b: b.overdue_hours, reverse=True)
        return breaches

    def report(
        self,
        applications: Sequence[Application],
        as_of: datetime | None = None,
    ) -> SLAReport:
        """Build a complete SLA compliance and time-to-hire velocity report."""
        now = as_of or datetime.now(timezone.utc)
        by_stage: dict[ApplicationStage, list[float]] = defaultdict(list)
        tth_days: list[float] = []

        for app in applications:
            for stage, hours in self._stage_durations(app, now):
                by_stage[stage].append(hours)
            if app.stage is ApplicationStage.HIRED:
                hired_at = app.stage_entered_at(ApplicationStage.HIRED)
                tth_days.append(max(0.0, (hired_at - app.created_at).total_seconds() / 86400.0))

        summaries: list[StageLatencySummary] = []
        for stage in sorted(by_stage, key=lambda s: s.value):
            vals = by_stage[stage]
            target = self.sla_hours.get(stage)
            if target is not None and vals:
                compliant = sum(1 for v in vals if v <= target) / len(vals)
            else:
                compliant = 1.0
            summaries.append(
                StageLatencySummary(
                    stage=stage,
                    sample_count=len(vals),
                    mean_hours=sum(vals) / len(vals),
                    median_hours=_percentile(vals, 0.50),
                    p90_hours=_percentile(vals, 0.90),
                    sla_target_hours=target,
                    compliance_rate=compliant,
                )
            )

        breaches = self.find_breaches(applications, as_of=now)
        return SLAReport(
            hired_count=len(tth_days),
            median_time_to_hire_days=_percentile(tth_days, 0.50),
            p90_time_to_hire_days=_percentile(tth_days, 0.90),
            stage_summaries=tuple(summaries),
            active_breaches=tuple(breaches),
        )
