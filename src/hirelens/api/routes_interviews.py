"""Structured interview scheduling and scorecard API routes."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

try:
    from fastapi import APIRouter, HTTPException, Query  # type: ignore

    FASTAPI_AVAILABLE = True
except ImportError:
    APIRouter = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False

from .schemas import (
    InterviewCreate,
    InterviewResponse,
    ScorecardResponse,
    ScorecardSubmit,
)

QUESTION_TEMPLATES: Dict[str, str] = {
    "system_design": "Walk through how you would architect a fault-tolerant hiring pipeline at 10x traffic.",
    "python": "Describe a tricky concurrency or performance issue you diagnosed in Python.",
    "sql": "Explain how you would optimize a slow analytical query over millions of application records.",
    "communication": "Share an example where you aligned disagreeing stakeholders around a technical tradeoff.",
    "leadership": "Describe how you mentored an engineer through an ambiguous project.",
}


def build_interview_questions(competencies: List[str]) -> List[str]:
    """Generate structured behavioral/technical prompts for the given competencies."""
    prompts: List[str] = []
    for comp in competencies:
        key = comp.strip().lower().replace(" ", "_")
        if key in QUESTION_TEMPLATES:
            prompts.append(QUESTION_TEMPLATES[key])
        else:
            prompts.append(
                f"Give a concrete example demonstrating your proficiency in {comp.strip()}."
            )
    return prompts


class InterviewService:
    """In-memory store for structured interviews and evaluator scorecards."""

    def __init__(self) -> None:
        self._interviews: Dict[str, InterviewResponse] = {}
        self._scorecards: Dict[str, ScorecardResponse] = {}

    def schedule(self, payload: InterviewCreate) -> InterviewResponse:
        if payload.interview_id in self._interviews:
            raise ValueError(f"Interview '{payload.interview_id}' already exists")
        competencies = [c.strip() for c in payload.competencies if c.strip()] or [
            "system_design",
            "communication",
        ]
        record = InterviewResponse(
            interview_id=payload.interview_id,
            candidate_id=payload.candidate_id,
            job_id=payload.job_id,
            interviewer_id=payload.interviewer_id,
            stage=payload.stage,
            scheduled_at=payload.scheduled_at,
            status="scheduled",
            competencies=competencies,
            questions=build_interview_questions(competencies),
        )
        self._interviews[record.interview_id] = record
        return record

    def get_interview(self, interview_id: str) -> InterviewResponse:
        if interview_id not in self._interviews:
            raise KeyError(f"Interview '{interview_id}' not found")
        return self._interviews[interview_id]

    def list_interviews(
        self,
        candidate_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> List[InterviewResponse]:
        items = list(self._interviews.values())
        if candidate_id is not None:
            items = [i for i in items if i.candidate_id == candidate_id]
        if job_id is not None:
            items = [i for i in items if i.job_id == job_id]
        return sorted(items, key=lambda i: i.interview_id)

    def submit_scorecard(self, payload: ScorecardSubmit) -> ScorecardResponse:
        if payload.scorecard_id in self._scorecards:
            raise ValueError(f"Scorecard '{payload.scorecard_id}' already exists")
        if payload.interview_id not in self._interviews:
            raise KeyError(f"Interview '{payload.interview_id}' not found")
        avg = (
            round(sum(c.rating for c in payload.criteria) / len(payload.criteria), 2)
            if payload.criteria
            else 0.0
        )
        card = ScorecardResponse(
            scorecard_id=payload.scorecard_id,
            interview_id=payload.interview_id,
            candidate_id=payload.candidate_id,
            interviewer_id=payload.interviewer_id,
            recommendation=payload.recommendation,
            average_rating=avg,
            criteria=list(payload.criteria),
            notes=payload.notes,
        )
        self._scorecards[card.scorecard_id] = card

        interview = self._interviews[payload.interview_id]
        updated = interview.to_dict()
        updated["status"] = "completed"
        self._interviews[payload.interview_id] = InterviewResponse(**updated)
        return card

    def list_scorecards(
        self,
        candidate_id: Optional[str] = None,
        interviewer_id: Optional[str] = None,
    ) -> List[ScorecardResponse]:
        items = list(self._scorecards.values())
        if candidate_id is not None:
            items = [s for s in items if s.candidate_id == candidate_id]
        if interviewer_id is not None:
            items = [s for s in items if s.interviewer_id == interviewer_id]
        return sorted(items, key=lambda s: s.scorecard_id)

    def calibration_summary(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        cards = list(self._scorecards.values())
        if job_id is not None:
            valid_interviews = {
                i.interview_id for i in self._interviews.values() if i.job_id == job_id
            }
            cards = [c for c in cards if c.interview_id in valid_interviews]
        if not cards:
            return {
                "job_id": job_id,
                "scorecard_count": 0,
                "overall_mean_rating": 0.0,
                "interviewer_means": {},
                "recommendation_counts": {},
            }
        overall_mean = round(sum(c.average_rating for c in cards) / len(cards), 2)
        by_interviewer: Dict[str, List[float]] = {}
        rec_counts: Counter[str] = Counter()
        for card in cards:
            by_interviewer.setdefault(card.interviewer_id, []).append(card.average_rating)
            rec_key = (
                card.recommendation.value
                if hasattr(card.recommendation, "value")
                else str(card.recommendation)
            )
            rec_counts[rec_key] += 1
        interviewer_means = {
            iid: round(sum(vals) / len(vals), 2) for iid, vals in sorted(by_interviewer.items())
        }
        return {
            "job_id": job_id,
            "scorecard_count": len(cards),
            "overall_mean_rating": overall_mean,
            "interviewer_means": interviewer_means,
            "recommendation_counts": dict(rec_counts),
        }


default_interview_service = InterviewService()

if FASTAPI_AVAILABLE:
    router = APIRouter(prefix="/api/v1", tags=["interviews"])

    @router.post("/interviews", response_model=InterviewResponse, status_code=201)
    async def create_interview(payload: InterviewCreate) -> Any:
        try:
            return default_interview_service.schedule(payload)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/interviews", response_model=List[InterviewResponse])
    async def list_interviews(
        candidate_id: Optional[str] = Query(default=None),
        job_id: Optional[str] = Query(default=None),
    ) -> Any:
        return default_interview_service.list_interviews(candidate_id=candidate_id, job_id=job_id)

    @router.get("/interviews/{interview_id}", response_model=InterviewResponse)
    async def get_interview(interview_id: str) -> Any:
        try:
            return default_interview_service.get_interview(interview_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/scorecards", response_model=ScorecardResponse, status_code=201)
    async def submit_scorecard(payload: ScorecardSubmit) -> Any:
        try:
            return default_interview_service.submit_scorecard(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/scorecards", response_model=List[ScorecardResponse])
    async def list_scorecards(
        candidate_id: Optional[str] = Query(default=None),
        interviewer_id: Optional[str] = Query(default=None),
    ) -> Any:
        return default_interview_service.list_scorecards(
            candidate_id=candidate_id, interviewer_id=interviewer_id
        )

    @router.get("/interviews/calibration/summary")
    async def get_calibration_summary(job_id: Optional[str] = Query(default=None)) -> Any:
        return default_interview_service.calibration_summary(job_id=job_id)

else:
    router = None  # type: ignore[assignment]


__all__ = [
    "InterviewService",
    "QUESTION_TEMPLATES",
    "build_interview_questions",
    "default_interview_service",
    "router",
]
