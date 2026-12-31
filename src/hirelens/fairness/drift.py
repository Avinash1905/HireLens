"""Population Stability Index (PSI) score drift monitor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .base import (
    AuditContext,
    AuditFinding,
    AuditReport,
    AuditSeverity,
    AuditStatus,
    CandidateOutcome,
    build_cohort_index,
)


@dataclass(frozen=True)
class BinDrift:
    """Distribution shift details for a single score histogram bin."""

    lower: float
    upper: float
    baseline_pct: float
    current_pct: float
    psi_contribution: float

    def to_dict(self) -> dict[str, float]:
        """Serialize bin drift statistics."""
        return {
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "baseline_pct": round(self.baseline_pct, 4),
            "current_pct": round(self.current_pct, 4),
            "psi_contribution": round(self.psi_contribution, 5),
        }


@dataclass(frozen=True)
class DriftResult:
    """Aggregate distribution drift summary between two score sets."""

    label: str
    psi: float
    tvd: float
    ks_statistic: float
    baseline_mean: float
    current_mean: float
    baseline_count: int
    current_count: int
    status: AuditStatus
    bins: tuple[BinDrift, ...]

    @property
    def mean_shift(self) -> float:
        """Difference between current and baseline mean scores."""
        return self.current_mean - self.baseline_mean

    def to_dict(self) -> dict[str, object]:
        """Serialize drift result to a plain dictionary."""
        return {
            "label": self.label,
            "psi": round(self.psi, 5),
            "tvd": round(self.tvd, 5),
            "ks_statistic": round(self.ks_statistic, 5),
            "mean_shift": round(self.mean_shift, 5),
            "baseline_count": self.baseline_count,
            "current_count": self.current_count,
            "status": self.status.value,
            "bins": [b.to_dict() for b in self.bins],
        }


def _bin_scores(scores: Sequence[float], edges: Sequence[float]) -> list[int]:
    num_bins = len(edges) - 1
    counts = [0] * num_bins
    for score in scores:
        clamped = min(max(score, edges[0]), edges[-1])
        placed = False
        for i in range(num_bins):
            upper_ok = clamped <= edges[i + 1] if i == num_bins - 1 else clamped < edges[i + 1]
            if edges[i] <= clamped and upper_ok:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def _ks_statistic(baseline: Sequence[float], current: Sequence[float]) -> float:
    """Compute the two-sample Kolmogorov-Smirnov statistic."""
    b_sorted = sorted(baseline)
    c_sorted = sorted(current)
    nb, nc = len(b_sorted), len(c_sorted)
    i = j = 0
    max_diff = 0.0
    while i < nb and j < nc:
        if b_sorted[i] <= c_sorted[j]:
            i += 1
        else:
            j += 1
        diff = abs((i / nb) - (j / nc))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def compute_psi_drift(
    baseline_scores: Sequence[float],
    current_scores: Sequence[float],
    label: str = "global",
    num_bins: int = 10,
    warn_threshold: float = 0.10,
    fail_threshold: float = 0.25,
    epsilon: float = 1e-4,
) -> DriftResult:
    """Compute PSI, total variation distance, and KS statistic across score bins."""
    if num_bins < 2:
        raise ValueError("num_bins must be at least 2")
    if not baseline_scores or not current_scores:
        raise ValueError("Both baseline_scores and current_scores must be non-empty")

    edges = [i / num_bins for i in range(num_bins + 1)]
    b_counts = _bin_scores(baseline_scores, edges)
    c_counts = _bin_scores(current_scores, edges)
    b_total = len(baseline_scores)
    c_total = len(current_scores)

    bin_results: list[BinDrift] = []
    psi_total = 0.0
    tvd_sum = 0.0

    for i in range(num_bins):
        b_pct = b_counts[i] / b_total
        c_pct = c_counts[i] / c_total
        b_adj = max(b_pct, epsilon)
        c_adj = max(c_pct, epsilon)
        contrib = (c_adj - b_adj) * math.log(c_adj / b_adj)
        psi_total += contrib
        tvd_sum += abs(c_pct - b_pct)
        bin_results.append(
            BinDrift(
                lower=edges[i],
                upper=edges[i + 1],
                baseline_pct=b_pct,
                current_pct=c_pct,
                psi_contribution=contrib,
            )
        )

    tvd = 0.5 * tvd_sum
    ks = _ks_statistic(baseline_scores, current_scores)
    if psi_total >= fail_threshold:
        status = AuditStatus.FAIL
    elif psi_total >= warn_threshold:
        status = AuditStatus.WARN
    else:
        status = AuditStatus.PASS

    return DriftResult(
        label=label,
        psi=psi_total,
        tvd=tvd,
        ks_statistic=ks,
        baseline_mean=sum(baseline_scores) / b_total,
        current_mean=sum(current_scores) / c_total,
        baseline_count=b_total,
        current_count=c_total,
        status=status,
        bins=tuple(bin_results),
    )


class ScoreDriftMonitor:
    """Monitors global and per-group score distribution drift against a baseline cohort."""

    def __init__(
        self,
        baseline_outcomes: Sequence[CandidateOutcome],
        num_bins: int = 10,
        warn_threshold: float = 0.10,
        fail_threshold: float = 0.25,
    ) -> None:
        if not baseline_outcomes:
            raise ValueError("baseline_outcomes must be non-empty")
        self.baseline_outcomes = tuple(baseline_outcomes)
        self.num_bins = num_bins
        self.warn_threshold = warn_threshold
        self.fail_threshold = fail_threshold

    @property
    def name(self) -> str:
        """Unique auditor identifier."""
        return "score_drift_monitor"

    def audit(self, outcomes: Sequence[CandidateOutcome], context: AuditContext) -> AuditReport:
        """Evaluate global and subgroup score drift relative to baseline outcomes."""
        if len(outcomes) < context.min_group_size or len(self.baseline_outcomes) < context.min_group_size:
            return AuditReport(
                auditor_name=self.name,
                status=AuditStatus.INSUFFICIENT_DATA,
                metrics={},
                summary="Insufficient samples to compute PSI score drift.",
            )

        results: list[DriftResult] = [
            compute_psi_drift(
                [o.score for o in self.baseline_outcomes],
                [o.score for o in outcomes],
                label="global",
                num_bins=self.num_bins,
                warn_threshold=self.warn_threshold,
                fail_threshold=self.fail_threshold,
            )
        ]
        findings: list[AuditFinding] = []

        for attr in context.protected_attributes:
            base_groups = build_cohort_index(self.baseline_outcomes, attr)
            curr_groups = build_cohort_index(outcomes, attr)
            for grp in sorted(set(base_groups) & set(curr_groups)):
                if len(base_groups[grp]) < context.min_group_size or len(curr_groups[grp]) < context.min_group_size:
                    continue
                res = compute_psi_drift(
                    [o.score for o in base_groups[grp]],
                    [o.score for o in curr_groups[grp]],
                    label=f"{attr}={grp}",
                    num_bins=self.num_bins,
                    warn_threshold=self.warn_threshold,
                    fail_threshold=self.fail_threshold,
                )
                results.append(res)

        for res in results:
            if res.status is AuditStatus.PASS:
                continue
            severity = AuditSeverity.HIGH if res.status is AuditStatus.FAIL else AuditSeverity.MEDIUM
            findings.append(
                AuditFinding(
                    code="SCORE_DRIFT_DETECTED",
                    message=f"PSI={res.psi:.4f} (KS={res.ks_statistic:.3f}) for slice '{res.label}'.",
                    severity=severity,
                    group=res.label,
                    metric_value=round(res.psi, 5),
                    threshold=self.fail_threshold if res.status is AuditStatus.FAIL else self.warn_threshold,
                    recommendation="Inspect upstream feature pipelines and re-calibrate score cutoffs.",
                )
            )

        overall = (
            AuditStatus.FAIL
            if any(r.status is AuditStatus.FAIL for r in results)
            else AuditStatus.WARN
            if any(r.status is AuditStatus.WARN for r in results)
            else AuditStatus.PASS
        )
        return AuditReport(
            auditor_name=self.name,
            status=overall,
            metrics={"drift_slices": [r.to_dict() for r in results]},
            findings=tuple(findings),
            summary=f"Monitored {len(results)} cohort slices; global PSI={results[0].psi:.4f}.",
        )
