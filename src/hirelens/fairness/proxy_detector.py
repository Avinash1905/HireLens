"""Proxy-feature correlation detector for fairness auditing."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from .base import (
    AuditContext,
    AuditFinding,
    AuditReport,
    AuditSeverity,
    AuditStatus,
    CandidateOutcome,
)


@dataclass(frozen=True)
class ProxyAssociation:
    """Measured association strength between a candidate feature and protected attribute."""

    feature: str
    protected_attribute: str
    method: str
    statistic: float
    sample_size: int
    top_value_mapping: dict[str, str]
    severity: AuditSeverity

    @property
    def is_proxy_risk(self) -> bool:
        """Return True when association severity is MEDIUM or above."""
        return self.severity in (AuditSeverity.MEDIUM, AuditSeverity.HIGH, AuditSeverity.CRITICAL)

    def to_dict(self) -> dict[str, object]:
        """Serialize association metrics into a JSON-compatible dict."""
        return {
            "feature": self.feature,
            "protected_attribute": self.protected_attribute,
            "method": self.method,
            "statistic": round(self.statistic, 4),
            "sample_size": self.sample_size,
            "top_value_mapping": dict(self.top_value_mapping),
            "severity": self.severity.value,
        }


def _cramers_v(pairs: Sequence[tuple[str, str]]) -> tuple[float, dict[str, str]]:
    """Compute bias-corrected Cramers V between two categorical sequences."""
    n = len(pairs)
    if n < 2:
        return 0.0, {}

    joint: Counter[tuple[str, str]] = Counter(pairs)
    row_counts: Counter[str] = Counter()
    col_counts: Counter[str] = Counter()
    per_feature: dict[str, Counter[str]] = defaultdict(Counter)

    for feat, prot in pairs:
        row_counts[feat] += 1
        col_counts[prot] += 1
        per_feature[feat][prot] += 1

    r = len(row_counts)
    k = len(col_counts)
    if r < 2 or k < 2:
        return 0.0, {}

    chi2 = 0.0
    for (feat, prot), obs in joint.items():
        expected = (row_counts[feat] * col_counts[prot]) / n
        if expected > 0.0:
            chi2 += ((obs - expected) ** 2) / expected

    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, n - 1))
    r_corr = r - ((r - 1) ** 2) / max(1, n - 1)
    k_corr = k - ((k - 1) ** 2) / max(1, n - 1)
    denom = min(k_corr - 1.0, r_corr - 1.0)
    v = math.sqrt(phi2_corr / denom) if denom > 0.0 else 0.0

    mapping = {feat: counts.most_common(1)[0][0] for feat, counts in per_feature.items()}
    return min(1.0, v), mapping


def _max_point_biserial(pairs: Sequence[tuple[float, str]]) -> tuple[float, dict[str, str]]:
    """Compute maximum absolute point-biserial correlation across attribute groups."""
    n = len(pairs)
    if n < 3:
        return 0.0, {}

    values = [v for v, _ in pairs]
    mean_all = sum(values) / n
    var = sum((v - mean_all) ** 2 for v in values) / n
    std = math.sqrt(var)
    if std == 0.0:
        return 0.0, {}

    groups: dict[str, list[float]] = defaultdict(list)
    for val, grp in pairs:
        groups[grp].append(val)
    if len(groups) < 2:
        return 0.0, {}

    best_r = 0.0
    group_means: dict[str, str] = {}
    for grp, g_vals in groups.items():
        n1 = len(g_vals)
        n0 = n - n1
        if n1 == 0 or n0 == 0:
            continue
        m1 = sum(g_vals) / n1
        m0 = (sum(values) - sum(g_vals)) / n0
        r_pb = abs(((m1 - m0) / std) * math.sqrt((n1 * n0) / (n * n)))
        group_means[grp] = f"{m1:.3f}"
        if r_pb > best_r:
            best_r = r_pb
    return min(1.0, best_r), group_means


class ProxyFeatureDetector:
    """Detects non-protected metadata features correlated with protected attributes."""

    def __init__(
        self,
        warn_threshold: float = 0.25,
        high_threshold: float = 0.45,
        critical_threshold: float = 0.65,
        candidate_features: Sequence[str] | None = None,
    ) -> None:
        if not (0.0 < warn_threshold < high_threshold < critical_threshold <= 1.0):
            raise ValueError("Thresholds must satisfy 0 < warn < high < critical <= 1")
        self.warn_threshold = warn_threshold
        self.high_threshold = high_threshold
        self.critical_threshold = critical_threshold
        self.candidate_features = tuple(candidate_features) if candidate_features else None

    @property
    def name(self) -> str:
        """Unique auditor identifier."""
        return "proxy_feature_detector"

    def _classify(self, value: float) -> AuditSeverity:
        if value >= self.critical_threshold:
            return AuditSeverity.CRITICAL
        if value >= self.high_threshold:
            return AuditSeverity.HIGH
        if value >= self.warn_threshold:
            return AuditSeverity.MEDIUM
        if value >= self.warn_threshold * 0.6:
            return AuditSeverity.LOW
        return AuditSeverity.INFO

    def scan_features(
        self,
        records: Sequence[Mapping[str, object]],
        protected_attributes: Sequence[str],
        features: Sequence[str] | None = None,
        min_samples: int = 10,
    ) -> list[ProxyAssociation]:
        """Compute association strengths for every feature-attribute pair."""
        if not records or not protected_attributes:
            return []
        feature_names = tuple(features) if features else self._infer_features(records, protected_attributes)
        results: list[ProxyAssociation] = []

        for attr in protected_attributes:
            for feat in feature_names:
                raw_pairs = [
                    (rec[feat], str(rec[attr]).strip())
                    for rec in records
                    if feat in rec and attr in rec and rec[feat] is not None and str(rec[attr]).strip()
                ]
                if len(raw_pairs) < min_samples:
                    continue
                numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x, _ in raw_pairs)
                if numeric:
                    stat, mapping = _max_point_biserial([(float(x), g) for x, g in raw_pairs])
                    method = "point_biserial"
                else:
                    stat, mapping = _cramers_v([(str(x).strip(), g) for x, g in raw_pairs])
                    method = "cramers_v"
                results.append(
                    ProxyAssociation(
                        feature=feat,
                        protected_attribute=attr,
                        method=method,
                        statistic=stat,
                        sample_size=len(raw_pairs),
                        top_value_mapping=mapping,
                        severity=self._classify(stat),
                    )
                )

        results.sort(key=lambda a: a.statistic, reverse=True)
        return results

    def audit(self, outcomes: Sequence[CandidateOutcome], context: AuditContext) -> AuditReport:
        """Run proxy correlation analysis against CandidateOutcome metadata."""
        records: list[dict[str, object]] = []
        for outcome in outcomes:
            row: dict[str, object] = dict(outcome.metadata)
            row.update(outcome.attributes)
            records.append(row)

        associations = self.scan_features(
            records=records,
            protected_attributes=context.protected_attributes,
            features=self.candidate_features,
            min_samples=context.min_group_size,
        )
        if not associations:
            return AuditReport(
                auditor_name=self.name,
                status=AuditStatus.INSUFFICIENT_DATA,
                metrics={"associations": []},
                summary="Insufficient metadata features to evaluate proxy correlations.",
            )

        findings = [
            AuditFinding(
                code="PROXY_FEATURE_RISK",
                message=(
                    f"Feature '{assoc.feature}' correlates with '{assoc.protected_attribute}' "
                    f"({assoc.method}={assoc.statistic:.3f})."
                ),
                severity=assoc.severity,
                attribute=assoc.protected_attribute,
                metric_value=round(assoc.statistic, 4),
                threshold=self.warn_threshold,
                recommendation=f"Evaluate dropping or regularizing feature '{assoc.feature}'.",
            )
            for assoc in associations
            if assoc.is_proxy_risk
        ]
        if any(a.severity in (AuditSeverity.HIGH, AuditSeverity.CRITICAL) for a in associations):
            status = AuditStatus.FAIL
        elif findings:
            status = AuditStatus.WARN
        else:
            status = AuditStatus.PASS

        return AuditReport(
            auditor_name=self.name,
            status=status,
            metrics={"associations": [a.to_dict() for a in associations], "flagged_count": len(findings)},
            findings=tuple(findings),
            summary=f"Evaluated {len(associations)} feature-attribute pairs; flagged {len(findings)} proxy risks.",
        )

    @staticmethod
    def _infer_features(
        records: Sequence[Mapping[str, object]],
        protected_attributes: Sequence[str],
    ) -> tuple[str, ...]:
        protected = set(protected_attributes)
        keys: set[str] = set()
        for rec in records:
            keys.update(k for k in rec if k not in protected)
        return tuple(sorted(keys))
