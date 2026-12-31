"""Unit tests for PII anonymizer, disparate impact, parity metrics, and audit registry."""

from __future__ import annotations

import pytest

from hirelens.fairness.anonymizer import AnonymizationConfig, ResumeAnonymizer
from hirelens.fairness.base import (
    AuditContext,
    AuditorRegistry,
    AuditStatus,
    CandidateOutcome,
    summarize_reports,
)
from hirelens.fairness.disparate_impact import DisparateImpactAuditor
from hirelens.fairness.parity_metrics import (
    ParityMetricsAuditor,
    compute_confusion_counts,
    compute_parity_summary,
)


def test_resume_anonymizer_redacts_and_restores(sample_resume_text: str) -> None:
    anonymizer = ResumeAnonymizer(AnonymizationConfig(preserve_token_hash=True))
    res = anonymizer.anonymize(sample_resume_text, candidate_names=["Jordan Rivera"])
    assert "jordan.rivera@example.com" not in res.anonymized_text
    assert "(555) 234-5678" not in res.anonymized_text
    assert "Jordan" not in res.anonymized_text
    assert "2019" not in res.anonymized_text
    assert "They led" in res.anonymized_text
    assert res.total_redactions >= 5

    restored = anonymizer.deanonymize(res.anonymized_text, res.token_map)
    assert "jordan.rivera@example.com" in restored
    assert "Jordan" in restored


def _build_outcomes(rate_a: int, rate_b: int, n: int = 20) -> list[CandidateOutcome]:
    rows: list[CandidateOutcome] = []
    for i in range(n):
        rows.append(
            CandidateOutcome(
                candidate_id=f"a-{i}",
                selected=i < rate_a,
                score=0.8 if i < rate_a else 0.3,
                attributes={"group": "A"},
                qualified=i < rate_a,
            )
        )
        rows.append(
            CandidateOutcome(
                candidate_id=f"b-{i}",
                selected=i < rate_b,
                score=0.8 if i < rate_b else 0.3,
                attributes={"group": "B"},
                qualified=i < max(rate_b, 10),
            )
        )
    return rows


def test_disparate_impact_auditor_pass_and_fail() -> None:
    ctx = AuditContext(job_id="job-1", protected_attributes=("group",), min_group_size=10)
    auditor = DisparateImpactAuditor(ratio_threshold=0.80)

    passing = auditor.audit(_build_outcomes(10, 9), ctx)
    assert passing.status is AuditStatus.PASS

    failing = auditor.audit(_build_outcomes(14, 6), ctx)
    assert failing.status is AuditStatus.FAIL
    assert any(f.code == "DISPARATE_IMPACT_VIOLATION" for f in failing.findings)


def test_parity_metrics_and_registry_summary() -> None:
    outcomes = _build_outcomes(12, 6)
    counts = compute_confusion_counts(outcomes)
    assert counts.total == 40

    parity = compute_parity_summary("group", outcomes, min_group_size=10)
    assert parity is not None
    assert parity.demographic_parity_diff == pytest.approx(0.30)

    registry = AuditorRegistry()
    registry.register(DisparateImpactAuditor())
    registry.register(ParityMetricsAuditor(max_dp_diff=0.10))
    reports = registry.run_all(outcomes, AuditContext("job-1", ("group",), min_group_size=10))
    summary = summarize_reports(reports)
    assert summary["overall_status"] == "fail"
    assert summary["report_count"] == 2
