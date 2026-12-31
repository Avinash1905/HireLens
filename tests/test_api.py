"""Unit tests for API schemas, middleware rate limiting, services, and SDK client."""

from __future__ import annotations

import pytest

from hirelens.api.client import HireLensClient, HireLensClientError
from hirelens.api.middleware import RateLimitConfig, TokenBucketRateLimiter
from hirelens.api.routes_admin import AdminComplianceService
from hirelens.api.routes_candidates import CandidateService
from hirelens.api.schemas import (
    CandidateCreate,
    JdLintRequest,
    MatchRequest,
    ResumeIngestRequest,
)


def test_token_bucket_rate_limiter_enforces_and_refills() -> None:
    now = [0.0]
    limiter = TokenBucketRateLimiter(
        RateLimitConfig(requests_per_minute=60.0, burst=2),
        clock=lambda: now[0],
    )
    assert limiter.check("ip-1").allowed is True
    assert limiter.check("ip-1").allowed is True
    denied = limiter.check("ip-1")
    assert denied.allowed is False
    assert "Retry-After" in denied.to_headers()

    now[0] += 1.5
    assert limiter.check("ip-1").allowed is True


def test_candidate_ingest_and_match_workflow(sample_resume_text: str) -> None:
    service = CandidateService()
    service.create(
        CandidateCreate(
            candidate_id="c1",
            full_name="Jordan Rivera",
            email="jordan@example.com",
            job_id="job-1",
        )
    )
    service.create(
        CandidateCreate(
            candidate_id="c2",
            full_name="Alex Chen",
            email="alex@example.com",
            job_id="job-1",
            skills=["java"],
            resume_text="Java Spring developer",
        )
    )
    ingested = service.ingest_resume(
        ResumeIngestRequest(
            candidate_id="c1",
            text=sample_resume_text,
            anonymize=True,
            candidate_names=["Jordan Rivera"],
        )
    )
    assert ingested.anonymized is True
    assert "python" in ingested.extracted_skills

    matched = service.match(
        MatchRequest(
            job_id="job-1",
            job_description="Looking for Python FastAPI Kubernetes engineer",
            required_skills=["python", "fastapi", "kubernetes"],
        )
    )
    assert matched.total_candidates == 2
    assert matched.results[0].candidate_id == "c1"
    assert matched.results[0].total_score > matched.results[1].total_score


def test_admin_jd_linter_records_audit_entry() -> None:
    admin = AdminComplianceService()
    res = admin.lint_job_description(
        JdLintRequest(text="Seeking a rockstar culture fit engineer.", role_title="Backend")
    )
    assert res.issue_count == 2
    assert res.inclusivity_score == pytest.approx(80.0)
    assert len(admin.list_audit_log(action="jd_lint")) == 1


def test_sdk_client_custom_transport_and_error_handling() -> None:
    calls: list[tuple[str, str]] = []

    def fake_transport(method: str, path: str, body: object, headers: dict[str, str]) -> tuple[int, object]:
        calls.append((method, path))
        if path == "/health":
            return 200, {"status": "ok"}
        return 404, {"detail": "not found"}

    client = HireLensClient(api_key="tok-123", transport=fake_transport)
    assert client.health() == {"status": "ok"}
    with pytest.raises(HireLensClientError) as exc_info:
        client.list_candidates(job_id="missing")
    assert exc_info.value.status_code == 404
    assert ("GET", "/health") in calls
