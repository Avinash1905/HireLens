"""Deterministic synthetic recruiting cohort generator and benchmark harness."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from .base import Application, ApplicationStage, PipelineStateMachine
from .exporter import BulkExportBuilder, ExportOptions
from .funnel import FunnelAnalyzer
from .sla import SLATracker
from .source_analytics import SourceAnalyticsEngine

DEFAULT_SOURCES: tuple[str, ...] = ("referral", "inbound", "linkedin", "agency", "university")
DEFAULT_PROGRESSION: tuple[ApplicationStage, ...] = (
    ApplicationStage.SCREENING,
    ApplicationStage.PHONE_SCREEN,
    ApplicationStage.TECHNICAL,
    ApplicationStage.ONSITE,
    ApplicationStage.OFFER,
    ApplicationStage.HIRED,
)


@dataclass(frozen=True)
class BenchmarkStepTiming:
    """Latency and throughput measurement for one benchmarked pipeline stage."""

    name: str
    duration_ms: float
    items_processed: int

    @property
    def items_per_second(self) -> float:
        """Processing throughput expressed as items per second."""
        return (self.items_processed / (self.duration_ms / 1000.0)) if self.duration_ms > 0 else 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize timing entry."""
        return {
            "name": self.name,
            "duration_ms": round(self.duration_ms, 3),
            "items_processed": self.items_processed,
            "items_per_second": round(self.items_per_second, 1),
        }


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    """Aggregate benchmark summary across all pipeline subsystems."""

    cohort_size: int
    seed: int
    total_duration_ms: float
    hired_count: int
    sla_breach_count: int
    timings: tuple[BenchmarkStepTiming, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize full benchmark result."""
        return {
            "cohort_size": self.cohort_size,
            "seed": self.seed,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "hired_count": self.hired_count,
            "sla_breach_count": self.sla_breach_count,
            "timings": [t.to_dict() for t in self.timings],
        }


def generate_synthetic_applications(
    count: int = 250,
    seed: int = 42,
    job_count: int = 5,
    base_time: datetime | None = None,
) -> list[Application]:
    """Generate a reproducible batch of realistic multi-stage ATS applications."""
    if count < 0:
        raise ValueError("count must be non-negative")
    rng = random.Random(seed)
    sm = PipelineStateMachine()
    origin = base_time or datetime(2026, 1, 1, tzinfo=timezone.utc)
    applications: list[Application] = []

    for i in range(count):
        created = origin + timedelta(hours=rng.randint(0, 24 * 60))
        source = rng.choice(DEFAULT_SOURCES)
        app = Application(
            application_id=f"app_{i:05d}",
            candidate_id=f"cand_{i:05d}",
            job_id=f"job_{(i % max(1, job_count)):03d}",
            source=source,
            created_at=created,
            updated_at=created,
            metadata={
                "score": round(min(1.0, max(0.0, rng.gauss(0.62, 0.16))), 4),
                "email": f"candidate{i}@example.com",
            },
        )
        cursor = created
        pass_boost = 0.08 if source == "referral" else 0.0
        for stage in DEFAULT_PROGRESSION:
            cursor += timedelta(hours=rng.randint(12, 110))
            roll = rng.random()
            if roll < 0.07:
                sm.transition(app, ApplicationStage.WITHDRAWN, "candidate", "accepted_other", occurred_at=cursor)
                break
            if roll < (0.34 - pass_boost):
                reason = rng.choice(("skills_gap", "experience_mismatch", "role_filled"))
                sm.transition(app, ApplicationStage.REJECTED, "system", reason, occurred_at=cursor)
                break
            if rng.random() < 0.12 and stage is not ApplicationStage.HIRED:
                # Leave a subset active mid-funnel for SLA breach testing
                sm.transition(app, stage, "recruiter", "progressed", occurred_at=cursor)
                break
            sm.transition(app, stage, "recruiter", "progressed", occurred_at=cursor)
        applications.append(app)
    return applications


def _time_step(name: str, item_count: int, fn: Callable[[], object]) -> tuple[BenchmarkStepTiming, object]:
    start = time.perf_counter()
    output = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return BenchmarkStepTiming(name=name, duration_ms=elapsed_ms, items_processed=item_count), output


class PipelineBenchmarkHarness:
    """Runs repeatable micro-benchmarks across HireLens pipeline analytics components."""

    def run(self, cohort_size: int = 500, seed: int = 42) -> BenchmarkSuiteResult:
        """Generate a synthetic cohort and benchmark funnel, SLA, source, and export steps."""
        suite_start = time.perf_counter()
        timings: list[BenchmarkStepTiming] = []
        as_of = datetime(2026, 4, 15, tzinfo=timezone.utc)

        t_gen, apps_obj = _time_step(
            "generate_cohort",
            cohort_size,
            lambda: generate_synthetic_applications(count=cohort_size, seed=seed),
        )
        timings.append(t_gen)
        apps: list[Application] = apps_obj  # type: ignore[assignment]

        t_funnel, funnel_obj = _time_step("funnel_analyze", cohort_size, lambda: FunnelAnalyzer().analyze(apps))
        timings.append(t_funnel)

        t_sla, sla_obj = _time_step("sla_report", cohort_size, lambda: SLATracker().report(apps, as_of=as_of))
        timings.append(t_sla)

        t_source, _ = _time_step("source_analytics", cohort_size, lambda: SourceAnalyticsEngine().analyze(apps))
        timings.append(t_source)

        t_export, _ = _time_step(
            "bulk_csv_export",
            cohort_size,
            lambda: BulkExportBuilder().export_applications(apps, ExportOptions(format="csv", redact_pii=True)),
        )
        timings.append(t_export)

        total_ms = (time.perf_counter() - suite_start) * 1000.0
        return BenchmarkSuiteResult(
            cohort_size=cohort_size,
            seed=seed,
            total_duration_ms=total_ms,
            hired_count=funnel_obj.total_hired,  # type: ignore[attr-defined]
            sla_breach_count=len(sla_obj.active_breaches),  # type: ignore[attr-defined]
            timings=tuple(timings),
        )
