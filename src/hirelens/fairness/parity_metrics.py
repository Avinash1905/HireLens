"""Demographic parity, equal opportunity, and equalized odds fairness metrics."""

from __future__ import annotations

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
class ConfusionCounts:
    """Binary confusion matrix counts for a single demographic cohort."""

    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def selection_rate(self) -> float:
        return (self.tp + self.fp) / self.total if self.total else 0.0

    @property
    def tpr(self) -> float | None:
        denom = self.tp + self.fn
        return self.tp / denom if denom else None

    @property
    def fpr(self) -> float | None:
        denom = self.fp + self.tn
        return self.fp / denom if denom else None

    @property
    def ppv(self) -> float | None:
        denom = self.tp + self.fp
        return self.tp / denom if denom else None


@dataclass(frozen=True)
class GroupParitySummary:
    """Per-attribute disparity summary across eligible demographic groups."""

    attribute: str
    group_rates: dict[str, dict[str, float | int | None]]
    demographic_parity_diff: float
    equal_opportunity_diff: float | None
    fpr_diff: float | None
    equalized_odds_diff: float | None
    predictive_parity_diff: float | None

    def to_dict(self) -> dict[str, object]:
        """Serialize parity summary into JSON-compatible data."""
        return {
            "attribute": self.attribute,
            "demographic_parity_diff": round(self.demographic_parity_diff, 6),
            "equal_opportunity_diff": _round_opt(self.equal_opportunity_diff),
            "fpr_diff": _round_opt(self.fpr_diff),
            "equalized_odds_diff": _round_opt(self.equalized_odds_diff),
            "predictive_parity_diff": _round_opt(self.predictive_parity_diff),
            "groups": self.group_rates,
        }


def _round_opt(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _range_gap(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return max(values) - min(values)


def compute_confusion_counts(outcomes: Sequence[CandidateOutcome]) -> ConfusionCounts:
    """Compute binary confusion counts for outcomes carrying a `qualified` label."""
    tp = fp = tn = fn = 0
    for item in outcomes:
        if item.qualified is None:
            continue
        if item.selected and item.qualified:
            tp += 1
        elif item.selected and not item.qualified:
            fp += 1
        elif not item.selected and item.qualified:
            fn += 1
        else:
            tn += 1
    return ConfusionCounts(tp=tp, fp=fp, tn=tn, fn=fn)


def compute_parity_summary(
    attribute: str,
    outcomes: Sequence[CandidateOutcome],
    min_group_size: int = 10,
) -> GroupParitySummary | None:
    """Calculate parity gaps for one attribute, returning None if fewer than 2 groups qualify."""
    cohorts = build_cohort_index(outcomes, attribute)
    eligible = {g: rows for g, rows in cohorts.items() if len(rows) >= min_group_size}
    if len(eligible) < 2:
        return None

    group_rates: dict[str, dict[str, float | int | None]] = {}
    sel_rates: list[float] = []
    tprs: list[float] = []
    fprs: list[float] = []
    ppvs: list[float] = []

    for group, rows in sorted(eligible.items()):
        sel_rate = sum(1 for r in rows if r.selected) / len(rows)
        sel_rates.append(sel_rate)

        labeled = [r for r in rows if r.qualified is not None]
        counts = compute_confusion_counts(labeled)
        if counts.tpr is not None:
            tprs.append(counts.tpr)
        if counts.fpr is not None:
            fprs.append(counts.fpr)
        if counts.ppv is not None:
            ppvs.append(counts.ppv)

        group_rates[group] = {
            "count": len(rows),
            "labeled_count": counts.total,
            "selection_rate": round(sel_rate, 6),
            "tpr": _round_opt(counts.tpr),
            "fpr": _round_opt(counts.fpr),
            "ppv": _round_opt(counts.ppv),
        }

    dp_diff = max(sel_rates) - min(sel_rates)
    eo_diff = _range_gap(tprs)
    fpr_diff = _range_gap(fprs)
    eq_odds_candidates = [g for g in (eo_diff, fpr_diff) if g is not None]
    eq_odds_diff = max(eq_odds_candidates) if eq_odds_candidates else None
    ppv_diff = _range_gap(ppvs)

    return GroupParitySummary(
        attribute=attribute,
        group_rates=group_rates,
        demographic_parity_diff=dp_diff,
        equal_opportunity_diff=eo_diff,
        fpr_diff=fpr_diff,
        equalized_odds_diff=eq_odds_diff,
        predictive_parity_diff=ppv_diff,
    )


class ParityMetricsAuditor:
    """Audits demographic parity and equalized odds gaps across protected attributes."""

    def __init__(
        self,
        max_dp_diff: float = 0.10,
        max_equalized_odds_diff: float = 0.10,
        warn_margin: float = 0.03,
    ) -> None:
        self.max_dp_diff = max_dp_diff
        self.max_equalized_odds_diff = max_equalized_odds_diff
        self.warn_margin = warn_margin

    @property
    def name(self) -> str:
        """Unique auditor identifier."""
        return "parity_and_equalized_odds"

    def _check_gap(
        self,
        findings: list[AuditFinding],
        attribute: str,
        code: str,
        label: str,
        value: float | None,
        limit: float,
    ) -> None:
        if value is None:
            return
        if value > limit:
            findings.append(
                AuditFinding(
                    code=code,
                    message=f"{label} for '{attribute}' is {value:.3f} (limit {limit:.3f}).",
                    severity=AuditSeverity.HIGH,
                    attribute=attribute,
                    metric_value=value,
                    threshold=limit,
                    recommendation="Calibrate thresholds per rubric dimension or inspect score drift.",
                )
            )
        elif value > max(0.0, limit - self.warn_margin):
            findings.append(
                AuditFinding(
                    code=f"{code}_WARN",
                    message=f"{label} for '{attribute}' is {value:.3f}, approaching limit {limit:.3f}.",
                    severity=AuditSeverity.LOW,
                    attribute=attribute,
                    metric_value=value,
                    threshold=limit,
                )
            )

    def audit(
        self,
        outcomes: Sequence[CandidateOutcome],
        context: AuditContext,
    ) -> AuditReport:
        """Evaluate parity metrics across every configured attribute."""
        summaries: dict[str, dict[str, object]] = {}
        findings: list[AuditFinding] = []

        for attribute in context.protected_attributes:
            summary = compute_parity_summary(attribute, outcomes, context.min_group_size)
            if summary is None:
                continue
            summaries[attribute] = summary.to_dict()
            self._check_gap(
                findings,
                attribute,
                "DEMOGRAPHIC_PARITY_GAP",
                "Demographic parity difference",
                summary.demographic_parity_diff,
                self.max_dp_diff,
            )
            self._check_gap(
                findings,
                attribute,
                "EQUALIZED_ODDS_GAP",
                "Equalized odds difference",
                summary.equalized_odds_diff,
                self.max_equalized_odds_diff,
            )

        if not summaries:
            status = AuditStatus.INSUFFICIENT_DATA
            text = "Not enough eligible groups to compute parity metrics."
        elif any(f.severity is AuditSeverity.HIGH for f in findings):
            status = AuditStatus.FAIL
            text = "Parity or equalized odds thresholds exceeded."
        elif findings:
            status = AuditStatus.WARN
            text = "Parity metrics are within limits but close to warning bounds."
        else:
            status = AuditStatus.PASS
            text = "All parity and equalized odds checks passed."

        return AuditReport(
            auditor_name=self.name,
            status=status,
            metrics={
                "max_dp_diff": self.max_dp_diff,
                "max_equalized_odds_diff": self.max_equalized_odds_diff,
                "attributes": summaries,
            },
            findings=tuple(findings),
            summary=text,
            evaluated_at=context.evaluated_at,
        )
