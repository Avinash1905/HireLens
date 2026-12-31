"""Taxonomy-aware skill overlap and alias matcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from hirelens.core.utils import clamp
from hirelens.matching.base import MatchResult, ScoreComponent, combine_weighted_scores
from hirelens.parsing.base import JobDescription, ResumeDocument
from hirelens.parsing.skills import SkillExtractor, SkillTaxonomy


@dataclass(frozen=True)
class SkillMatchConfig:
    """Weights and credit rules for skill overlap evaluation."""

    required_weight: float = 0.78
    preferred_weight: float = 0.22
    ancestor_partial_credit: float = 0.55
    sibling_partial_credit: float = 0.35
    empty_jd_default_score: float = 0.5


class SkillOverlapMatcher:
    """Score candidate-job fit using canonicalized skill overlap and taxonomy hierarchy."""

    name = "skill_overlap"

    def __init__(
        self,
        taxonomy: Optional[SkillTaxonomy] = None,
        config: Optional[SkillMatchConfig] = None,
    ) -> None:
        self.taxonomy = taxonomy or SkillTaxonomy()
        self.config = config or SkillMatchConfig()
        self._extractor = SkillExtractor(self.taxonomy)

    def _candidate_skills(self, resume: ResumeDocument) -> Set[str]:
        explicit = {self.taxonomy.normalize(item.canonical) for item in resume.skills}
        if explicit:
            return explicit
        return {item.canonical for item in self._extractor.extract(resume.raw_text)}

    def _candidate_ancestors(self, skills: Set[str]) -> Dict[str, str]:
        ancestors: Dict[str, str] = {}
        for skill in skills:
            for parent in self.taxonomy.ancestors(skill):
                ancestors.setdefault(parent, skill)
        return ancestors

    def _eval_bucket(
        self,
        target_skills: Sequence[str],
        candidate_skills: Set[str],
        candidate_ancestors: Dict[str, str],
    ) -> Tuple[float, List[str], List[str], List[str]]:
        targets = [self.taxonomy.normalize(s) for s in target_skills if s.strip()]
        if not targets:
            return self.config.empty_jd_default_score, [], [], []

        candidate_parent_map = {
            parent
            for skill in candidate_skills
            for parent in self.taxonomy.ancestors(skill)
        }
        matched: List[str] = []
        partial: List[str] = []
        missing: List[str] = []
        earned = 0.0

        for req in dict.fromkeys(targets):
            if req in candidate_skills:
                matched.append(req)
                earned += 1.0
                continue
            if req in candidate_ancestors:
                partial.append(req)
                earned += self.config.ancestor_partial_credit
                continue
            req_ancestors = set(self.taxonomy.ancestors(req))
            if req_ancestors & candidate_skills:
                partial.append(req)
                earned += self.config.ancestor_partial_credit
            elif req_ancestors & candidate_parent_map:
                partial.append(req)
                earned += self.config.sibling_partial_credit
            else:
                missing.append(req)

        total_unique = len(matched) + len(partial) + len(missing)
        score = clamp(earned / total_unique, 0.0, 1.0) if total_unique else 0.0
        return score, matched, partial, missing

    def score(self, resume: ResumeDocument, job: JobDescription) -> MatchResult:
        """Compare canonical skills between ``resume`` and ``job``."""
        cand_skills = self._candidate_skills(resume)
        cand_ancestors = self._candidate_ancestors(cand_skills)

        req_skills = job.required_skills or [item.canonical for item in self._extractor.extract(job.raw_text)]
        req_score, req_matched, req_partial, req_missing = self._eval_bucket(
            req_skills, cand_skills, cand_ancestors
        )
        pref_score, pref_matched, pref_partial, pref_missing = self._eval_bucket(
            job.preferred_skills, cand_skills, cand_ancestors
        )

        components = [
            ScoreComponent(
                name="required_skills",
                score=round(req_score, 4),
                weight=self.config.required_weight,
                explanation=f"Matched {len(req_matched)}/{len(req_matched) + len(req_partial) + len(req_missing)} required skills ({len(req_partial)} partial).",
                evidence=req_matched,
            )
        ]
        if job.preferred_skills:
            components.append(
                ScoreComponent(
                    name="preferred_skills",
                    score=round(pref_score, 4),
                    weight=self.config.preferred_weight,
                    explanation=f"Matched {len(pref_matched)}/{len(job.preferred_skills)} preferred skills ({len(pref_partial)} partial).",
                    evidence=pref_matched,
                )
            )
        overall = combine_weighted_scores(components)

        return MatchResult(
            candidate_id=resume.candidate_id,
            job_id=job.job_id,
            overall_score=overall,
            matcher_name=self.name,
            components=components,
            matched_skills=list(dict.fromkeys([*req_matched, *pref_matched])),
            partial_skills=list(dict.fromkeys([*req_partial, *pref_partial])),
            missing_skills=list(dict.fromkeys([*req_missing, *pref_missing])),
            metadata={
                "candidate_skill_count": len(cand_skills),
                "required_coverage": round(req_score, 4),
                "preferred_coverage": round(pref_score, 4) if job.preferred_skills else None,
            },
        )
