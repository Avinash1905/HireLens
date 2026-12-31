"""Candidates, resume ingestion, and explainable matching routes."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

try:
    from fastapi import APIRouter, HTTPException, Query  # type: ignore

    FASTAPI_AVAILABLE = True
except ImportError:
    APIRouter = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False

from hirelens.matching.hybrid import BM25Index, CandidateDocument
from hirelens.matching.rubric_scorer import RubricDimension, RubricScorer

from .schemas import (
    CandidateCreate,
    CandidateResponse,
    CandidateUpdate,
    MatchDimensionScore,
    MatchRequest,
    MatchResponse,
    MatchResultItem,
    PipelineStage,
    ResumeIngestRequest,
    ResumeIngestResponse,
)

DEFAULT_SKILL_VOCAB: tuple[str, ...] = (
    "python",
    "typescript",
    "react",
    "sql",
    "postgresql",
    "fastapi",
    "docker",
    "kubernetes",
    "aws",
    "gcp",
    "terraform",
    "redis",
    "kafka",
    "graphql",
    "machine learning",
    "nlp",
    "pytorch",
    "scikit-learn",
    "statistics",
    "git",
)


def extract_known_skills(
    text: str,
    vocabulary: Sequence[str] = DEFAULT_SKILL_VOCAB,
) -> List[str]:
    """Extract canonical skills present in free-form resume or job text."""
    lowered = text.lower()
    found: List[str] = []
    for skill in vocabulary:
        pattern = re.compile(r"\b" + re.escape(skill.lower()) + r"\b")
        if pattern.search(lowered):
            found.append(skill)
    return sorted(found)


def _anonymize_resume_text(text: str, candidate_names: List[str]) -> tuple[str, Dict[str, int]]:
    try:
        from hirelens.fairness.anonymizer import ResumeAnonymizer

        result = ResumeAnonymizer().anonymize(text, candidate_names=candidate_names)
        return result.anonymized_text, result.counts_by_category()
    except ImportError:
        cleaned = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
        return cleaned, {"email": cleaned.count("[EMAIL]")} if "[EMAIL]" in cleaned else {}


class CandidateService:
    """In-memory candidate repository with resume ingestion and hybrid matching."""

    def __init__(self) -> None:
        self._candidates: Dict[str, CandidateResponse] = {}

    def create(self, payload: CandidateCreate) -> CandidateResponse:
        if payload.candidate_id in self._candidates:
            raise ValueError(f"Candidate '{payload.candidate_id}' already exists")
        skills = sorted(set(s.strip().lower() for s in payload.skills if s.strip()))
        if not skills and payload.resume_text:
            skills = extract_known_skills(payload.resume_text)
        record = CandidateResponse(
            candidate_id=payload.candidate_id,
            full_name=payload.full_name,
            email=payload.email,
            job_id=payload.job_id,
            stage=payload.stage,
            skills=skills,
            years_experience=payload.years_experience,
            resume_text=payload.resume_text,
            metadata=dict(payload.metadata),
        )
        self._candidates[record.candidate_id] = record
        return record

    def get(self, candidate_id: str) -> CandidateResponse:
        if candidate_id not in self._candidates:
            raise KeyError(f"Candidate '{candidate_id}' not found")
        return self._candidates[candidate_id]

    def list(
        self,
        job_id: Optional[str] = None,
        stage: Optional[PipelineStage] = None,
    ) -> List[CandidateResponse]:
        items = list(self._candidates.values())
        if job_id is not None:
            items = [c for c in items if c.job_id == job_id]
        if stage is not None:
            items = [c for c in items if c.stage == stage]
        return sorted(items, key=lambda c: c.candidate_id)

    def update(self, candidate_id: str, payload: CandidateUpdate) -> CandidateResponse:
        current = self.get(candidate_id)
        data = current.to_dict()
        if payload.stage is not None:
            data["stage"] = payload.stage
        if payload.skills is not None:
            data["skills"] = sorted(set(s.strip().lower() for s in payload.skills if s.strip()))
        if payload.years_experience is not None:
            data["years_experience"] = payload.years_experience
        if payload.metadata is not None:
            merged = dict(current.metadata)
            merged.update(payload.metadata)
            data["metadata"] = merged
        updated = CandidateResponse(**data)
        self._candidates[candidate_id] = updated
        return updated

    def delete(self, candidate_id: str) -> None:
        if candidate_id not in self._candidates:
            raise KeyError(f"Candidate '{candidate_id}' not found")
        del self._candidates[candidate_id]

    def ingest_resume(self, payload: ResumeIngestRequest) -> ResumeIngestResponse:
        text = payload.text
        redactions: Dict[str, int] = {}
        if payload.anonymize:
            text, redactions = _anonymize_resume_text(text, payload.candidate_names)
        extracted = extract_known_skills(text)
        word_count = len(text.split())

        if payload.candidate_id in self._candidates:
            current = self._candidates[payload.candidate_id]
            data = current.to_dict()
            data["resume_text"] = text
            data["skills"] = sorted(set(current.skills) | set(extracted))
            data["blind_mode"] = payload.anonymize
            self._candidates[payload.candidate_id] = CandidateResponse(**data)

        return ResumeIngestResponse(
            candidate_id=payload.candidate_id,
            filename=payload.filename,
            extracted_skills=extracted,
            word_count=word_count,
            anonymized=payload.anonymize,
            redaction_counts=redactions,
            preview_text=text[:400],
        )

    def match(self, payload: MatchRequest) -> MatchResponse:
        pool = self.list(job_id=payload.job_id)
        if payload.candidate_ids is not None:
            allowed = set(payload.candidate_ids)
            pool = [c for c in self._candidates.values() if c.candidate_id in allowed]
        if not pool:
            return MatchResponse(job_id=payload.job_id, total_candidates=0, results=[])

        required = [s.strip().lower() for s in payload.required_skills if s.strip()]
        if not required:
            required = extract_known_skills(payload.job_description)

        docs = [
            CandidateDocument(
                candidate_id=c.candidate_id,
                text=f"{c.resume_text} {' '.join(c.skills)}",
            )
            for c in pool
        ]
        bm25 = BM25Index(docs)
        raw_lexical = dict(bm25.score_query(payload.job_description))
        max_lexical = max(raw_lexical.values(), default=0.0)

        w_lex = float(payload.weights.get("lexical", 0.45))
        w_skills = float(payload.weights.get("skills", 0.55))
        if w_lex + w_skills <= 0.0:
            w_lex, w_skills = 0.45, 0.55

        scorer = RubricScorer(
            dimensions=[
                RubricDimension(name="skills", weight=w_skills),
                RubricDimension(name="lexical", weight=w_lex),
            ]
        )

        scored_items: List[MatchResultItem] = []
        for candidate in pool:
            cand_skills = set(candidate.skills)
            matched = sorted(s for s in required if s in cand_skills)
            missing = sorted(s for s in required if s not in cand_skills)
            skill_score = (len(matched) / len(required)) if required else 0.5
            lex_score = (raw_lexical.get(candidate.candidate_id, 0.0) / max_lexical) if max_lexical > 0 else 0.0

            rubric = scorer.score_candidate(
                candidate.candidate_id,
                {"skills": skill_score, "lexical": lex_score},
            )
            dims = [
                MatchDimensionScore(
                    name=b.name,
                    score=round(b.normalized_score, 4),
                    weight=round(b.effective_weight, 4),
                    contribution=round(b.weighted_contribution, 4),
                )
                for b in rubric.breakdowns
            ]
            scored_items.append(
                MatchResultItem(
                    candidate_id=candidate.candidate_id,
                    job_id=payload.job_id,
                    total_score=round(rubric.total_score, 4),
                    band=rubric.band,
                    matched_skills=matched,
                    missing_skills=missing,
                    dimensions=dims,
                    rank=1,
                )
            )

        scored_items.sort(key=lambda item: (-item.total_score, item.candidate_id))
        ranked: List[MatchResultItem] = []
        for idx, item in enumerate(scored_items[: payload.top_k], start=1):
            data = item.to_dict()
            data["rank"] = idx
            ranked.append(MatchResultItem(**data))

        return MatchResponse(
            job_id=payload.job_id,
            total_candidates=len(pool),
            results=ranked,
        )


default_candidate_service = CandidateService()

if FASTAPI_AVAILABLE:
    router = APIRouter(prefix="/api/v1", tags=["candidates"])

    @router.post("/candidates", response_model=CandidateResponse, status_code=201)
    async def create_candidate(payload: CandidateCreate) -> Any:
        try:
            return default_candidate_service.create(payload)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/candidates", response_model=List[CandidateResponse])
    async def list_candidates(
        job_id: Optional[str] = Query(default=None),
        stage: Optional[PipelineStage] = Query(default=None),
    ) -> Any:
        return default_candidate_service.list(job_id=job_id, stage=stage)

    @router.get("/candidates/{candidate_id}", response_model=CandidateResponse)
    async def get_candidate(candidate_id: str) -> Any:
        try:
            return default_candidate_service.get(candidate_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.patch("/candidates/{candidate_id}", response_model=CandidateResponse)
    async def update_candidate(candidate_id: str, payload: CandidateUpdate) -> Any:
        try:
            return default_candidate_service.update(candidate_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/candidates/{candidate_id}", status_code=204)
    async def delete_candidate(candidate_id: str) -> None:
        try:
            default_candidate_service.delete(candidate_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/resumes/ingest", response_model=ResumeIngestResponse)
    async def ingest_resume(payload: ResumeIngestRequest) -> Any:
        return default_candidate_service.ingest_resume(payload)

    @router.post("/match", response_model=MatchResponse)
    async def match_candidates(payload: MatchRequest) -> Any:
        return default_candidate_service.match(payload)

else:
    router = None  # type: ignore[assignment]


__all__ = [
    "DEFAULT_SKILL_VOCAB",
    "CandidateService",
    "default_candidate_service",
    "extract_known_skills",
    "router",
]
