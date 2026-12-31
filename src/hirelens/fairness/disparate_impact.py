"""EEOC four-fifths (80%) rule disparate-impact auditor."""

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
class GroupSelectionStats:
    """Selection statistics for a single demographic group."""

    attribute: str
    group: str
    total: int
    selected: int
    selection_rate: float
    impact_ratio: float | None
    z_score: float | None
    p_value: float | None
    passes_four_fifths: bool | None

    def to_dict(self) -> dict[str, object]:
        """Serialize statistics to a JSON-compatible mapping."""
        return {
            "attribute": self.attribute,
            "group": self.group,
            "total": self.total,
            "selected": self.selected,
            "selection_rate": round(self.selection_rate, 6),
            "impact_ratio": None if self.impact_ratio is None else round(self.impact_ratio, 6),
            "z_score": None if self.z_score is None else round(self.z_score, 4),
            "p_value": None if self.p_value is None else round(self.p_value, 6),
            "passes_four_fifths": self.passes_four_fifths,
        }


def _two_proportion_z_test(
    selected_a: int,
    total_a: int,
    selected_b: int,
    total_b: int,
) -> tuple[float | None, float | None]:
    """Compute a two-sided z-score and p-value comparing two selection rates."""
    if total_a == 0 or total_b == 0:
        return None, None
    pooled = (selected_a + selected_b) / (total_a + total_b)
    variance = pooled * (1.0 - pooled) * ((1.0 / total_a) + (1.0 / total_b))
    if variance <= 0.0:
        return 0.0, 1.0
    rate_a = selected_a / total_a
    rate_b = selected_b / total_b
    z = (rate_a - rate_b) / math.sqrt(variance)
    # Normal survival function via error function for pure stdlib accuracy.
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p_value


class DisparateImpactAuditor:
    """Evaluates adverse impact using the four-fifths selection-rate ratio rule."""

    def __init__(
        self,
        ratio_threshold: float = 0.80,
        warn_margin: float = 0.05,
        alpha: float = 0.05,
    ) -> None:
        if not (0.0 < ratio_threshold <= 1.0):
            raise ValueError("ratio_threshold must be in (0.0, 1.0]")
        if not (0.0 <= warn_margin < 0.5):
            raise ValueError("warn_margin must be in [0.0, 0.5)")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0.0, 1.0)")
        self.ratio_threshold = ratio_threshold
        self.warn_margin = warn_margin
        self.alpha = alpha

    @property
    def name(self) -> str:
        """Unique auditor identifier."""
        return "disparate_impact_four_fifths"

    def _select_reference_group(
        self,
        attribute: str,
        eligible_rates: dict[str, float],
        context: AuditContext,
    ) -> str:
        configured = context.reference_groups.get(attribute)
        if configured and configured in eligible_rates:
            return configured
        return max(eligible_rates, key=lambda g: (eligible_rates[g], g))

    def _evaluate_attribute(
        self,
        attribute: str,
        outcomes: Sequence[CandidateOutcome],
        context: AuditContext,
    ) -> tuple[list[GroupSelectionStats], list[AuditFinding], str | None, bool]:
        cohorts = build_cohort_index(outcomes, attribute)
        eligible = {
            group: members
            for group, members in cohorts.items()
            if len(members) >= context.min_group_size
        }
        if len(eligible) < 2:
            return [], [], None, False

        rates = {
            group: sum(1 for m in members if m.selected) / len(members)
            for group, members in eligible.items()
        }
        ref_group = self._select_reference_group(attribute, rates, context)
        ref_members = eligible[ref_group]
        ref_selected = sum(1 for m in ref_members if m.selected)
        ref_rate = rates[ref_group]

        stats: list[GroupSelectionStats] = []
        findings: list[AuditFinding] = []
        for group, members in sorted(cohorts.items()):
            total = len(members)
            selected = sum(1 for m in members if m.selected)
            rate = selected / total if total else 0.0

            if group not in eligible:
                stats.append(
                    GroupSelectionStats(
                        attribute=attribute,
                        group=group,
                        total=total,
                        selected=selected,
                        selection_rate=rate,
                        impact_ratio=None,
                        z_score=None,
                        p_value=None,
                        passes_four_fifths=None,
                    )
                )
                findings.append(
                    AuditFinding(
                        code="SMALL_COHORT",
                        message=(
                            f"Group '{group}' for '{attribute}' has {total} candidates "
                            f"(below min_group_size={context.min_group_size})."
                        ),
                        severity=AuditSeverity.INFO,
                        attribute=attribute,
                        group=group,
                        metric_value=float(total),
                        threshold=float(context.min_group_size),
                    )
                )
                continue

            ratio = 1.0 if ref_rate == 0.0 else rate / ref_rate
            z_score, p_value = _two_proportion_z_test(selected, total, ref_selected, len(ref_members))
            passes = ratio >= self.ratio_threshold
            stats.append(
                GroupSelectionStats(
                    attribute=attribute,
                    group=group,
                    total=total,
                    selected=selected,
                    selection_rate=rate,
                    impact_ratio=ratio,
                    z_score=z_score,
                    p_value=p_value,
                    passes_four_fifths=passes,
                )
            )

            if group == ref_group:
                continue

            significant = p_value is not None and p_value < self.alpha
            if not passes:
                severity = AuditSeverity.HIGH if significant else AuditSeverity.MEDIUM
                findings.append(
                    AuditFinding(
                        code="DISPARATE_IMPACT_VIOLATION",
                        message=(
                            f"Group '{group}' ({attribute}) impact ratio {ratio:.3f} is below "
                            f"threshold {self.ratio_threshold:.2f} vs reference '{ref_group}' "
                            f"(p={p_value:.4f})."
                        ),
                        severity=severity,
                        attribute=attribute,
                        group=group,
                        metric_value=ratio,
                        threshold=self.ratio_threshold,
                        recommendation=(
                            "Review rubric weights, job-relatedness validation, and stage "
                            "drop-off before advancing automated decisions."
                        ),
                    )
                )
            elif ratio < self.ratio_threshold + self.warn_margin:
                findings.append(
                    AuditFinding(
                        code="DISPARATE_IMPACT_WARNING",
                        message=(
                            f"Group '{group}' ({attribute}) impact ratio {ratio:.3f} is near "
                            f"the {self.ratio_threshold:.2f} threshold."
                        ),
                        severity=AuditSeverity.LOW,
                        attribute=attribute,
                        group=group,
                        metric_value=ratio,
                        threshold=self.ratio_threshold,
                        recommendation="Monitor subsequent hiring cohorts for potential drift.",
                    )
                )

        return stats, findings, ref_group, True

    def audit(
        self,
        outcomes: Sequence[CandidateOutcome],
        context: AuditContext,
    ) -> AuditReport:
        """Run the four-fifths rule check across configured protected attributes."""
        all_stats: dict[str, list[dict[str, object]]] = {}
        reference_map: dict[str, str] = {}
        findings: list[AuditFinding] = []
        evaluated_any = False

        for attribute in context.protected_attributes:
            stats, attr_findings, ref_group, evaluated = self._evaluate_attribute(
                attribute, outcomes, context
            )
            if evaluated:
                evaluated_any = True
                assert ref_group is not None
                reference_map[attribute] = ref_group
                all_stats[attribute] = [s.to_dict() for s in stats]
            findings.extend(attr_findings)

        if not evaluated_any:
            status = AuditStatus.INSUFFICIENT_DATA
            summary = "Insufficient group sizes to compute disparate-impact ratios."
        elif any(f.code == "DISPARATE_IMPACT_VIOLATION" for f in findings):
            status = AuditStatus.FAIL
            summary = "One or more demographic groups fall below the four-fifths ratio threshold."
        elif any(f.code == "DISPARATE_IMPACT_WARNING" for f in findings):
            status = AuditStatus.WARN
            summary = "All groups pass the four-fifths rule, though some sit near the boundary."
        else:
            status = AuditStatus.PASS
            summary = "All evaluated groups satisfy the four-fifths disparate-impact threshold."

        return AuditReport(
            auditor_name=self.name,
            status=status,
            metrics={
                "ratio_threshold": self.ratio_threshold,
                "alpha": self.alpha,
                "reference_groups": reference_map,
                "groups": all_stats,
            },
            findings=tuple(findings),
            summary=summary,
            evaluated_at=context.evaluated_at,
        )
