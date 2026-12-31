"""Unit tests for interview guides, scorecards, and calibration summaries."""

from __future__ import annotations

import pytest

from hirelens.api.routes_interviews import InterviewService, build_interview_questions
from hirelens.api.schemas import (
    InterviewCreate,
    Recommendation,
    ScorecardCriterion,
    ScorecardSubmit,
)


def test_build_interview_questions_known_and_custom() -> None:
    prompts = build_interview_questions(["system_design", "distributed caching"])
    assert len(prompts) == 2
    assert "fault-tolerant" in prompts[0]
    assert "distributed caching" in prompts[1]


def test_interview_schedule_scorecard_and_calibration() -> None:
    service = InterviewService()
    interview = service.schedule(
        InterviewCreate(
            interview_id="int-1",
            candidate_id="cand-1",
            job_id="job-1",
            interviewer_id="rev-a",
            competencies=["python", "communication"],
        )
    )
    assert interview.status == "scheduled"
    assert len(interview.questions) == 2

    card = service.submit_scorecard(
        ScorecardSubmit(
            scorecard_id="sc-1",
            interview_id="int-1",
            candidate_id="cand-1",
            interviewer_id="rev-a",
            recommendation=Recommendation.STRONG_YES,
            criteria=[
                ScorecardCriterion(competency="python", rating=4, evidence="Strong async design"),
                ScorecardCriterion(competency="communication", rating=3, evidence="Clear tradeoffs"),
            ],
        )
    )
    assert card.average_rating == pytest.approx(3.5)
    assert service.get_interview("int-1").status == "completed"

    summary = service.calibration_summary(job_id="job-1")
    assert summary["scorecard_count"] == 1
    assert summary["overall_mean_rating"] == pytest.approx(3.5)
    assert summary["interviewer_means"] == {"rev-a": 3.5}
    assert summary["recommendation_counts"] == {"strong_yes": 1}


def test_submit_scorecard_rejects_unknown_interview() -> None:
    service = InterviewService()
    with pytest.raises(KeyError):
        service.submit_scorecard(
            ScorecardSubmit(
                scorecard_id="sc-missing",
                interview_id="nope",
                candidate_id="cand-1",
                interviewer_id="rev-a",
                recommendation=Recommendation.NO,
            )
        )
