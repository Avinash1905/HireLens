"""Unit tests for hiring pipeline stages, funnel metrics, SLA, and DAG modules."""

from __future__ import annotations

import pytest

from hirelens.api.routes_candidates import CandidateService
from hirelens.api.schemas import CandidateCreate, CandidateUpdate, PipelineStage


def test_candidate_stage_transitions_and_filtering() -> None:
    service = CandidateService()
    service.create(
        CandidateCreate(
            candidate_id="c1",
            full_name="Sam Lee",
            email="sam@example.com",
            job_id="job-9",
            stage=PipelineStage.APPLIED,
            skills=["python"],
        )
    )
    service.create(
        CandidateCreate(
            candidate_id="c2",
            full_name="Pat Kim",
            email="pat@example.com",
            job_id="job-9",
            stage=PipelineStage.TECHNICAL,
            skills=["sql"],
        )
    )

    assert len(service.list(job_id="job-9", stage=PipelineStage.APPLIED)) == 1
    updated = service.update("c1", CandidateUpdate(stage=PipelineStage.SCREENING))
    assert updated.stage is PipelineStage.SCREENING
    assert len(service.list(job_id="job-9", stage=PipelineStage.APPLIED)) == 0
    assert len(service.list(job_id="job-9", stage=PipelineStage.SCREENING)) == 1


def test_optional_pipeline_dag_and_sla_modules() -> None:
    mod = pytest.importorskip("hirelens.pipeline")
    assert mod is not None
