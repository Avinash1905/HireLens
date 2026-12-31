"""Structured competency question bank with stage, level, and tag lookup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .base import DifficultyLevel, InterviewQuestion, InterviewStage


def _default_questions() -> tuple[InterviewQuestion, ...]:
    return (
        InterviewQuestion(
            question_id="beh-001",
            prompt="Tell me about a time you resolved a high-severity production outage under pressure.",
            competency="incident_response",
            stage=InterviewStage.BEHAVIORAL,
            difficulty=DifficultyLevel.MID,
            duration_minutes=10,
            tags=("reliability", "ownership", "communication"),
            follow_ups=("How did you prevent recurrence?", "Who led stakeholder comms?"),
            expected_signals=("Clear timeline", "Blameless root-cause analysis", "Follow-up guardrails"),
        ),
        InterviewQuestion(
            question_id="beh-002",
            prompt="Describe a disagreement with a peer or manager over a technical approach and how you resolved it.",
            competency="collaboration",
            stage=InterviewStage.BEHAVIORAL,
            difficulty=DifficultyLevel.MID,
            duration_minutes=8,
            tags=("conflict", "influence", "teamwork"),
            follow_ups=("What trade-off mattered most?", "What would you change next time?"),
            expected_signals=("Evidence-based persuasion", "Empathy", "Commitment after decision"),
        ),
        InterviewQuestion(
            question_id="beh-003",
            prompt="Share an example where you simplified an overly complex system or process with measurable impact.",
            competency="engineering_judgment",
            stage=InterviewStage.BEHAVIORAL,
            difficulty=DifficultyLevel.SENIOR,
            duration_minutes=10,
            tags=("pragmatism", "architecture", "impact"),
            follow_ups=("What risks did you accept?", "How did you measure success?"),
            expected_signals=("Quantified outcome", "Clear scope cuts", "Stakeholder alignment"),
        ),
        InterviewQuestion(
            question_id="sys-001",
            prompt="Design a multi-tenant notification delivery service supporting email, SMS, and webhooks.",
            competency="system_design",
            stage=InterviewStage.SYSTEM_DESIGN,
            difficulty=DifficultyLevel.SENIOR,
            duration_minutes=25,
            tags=("distributed", "queues", "retries", "api"),
            follow_ups=("How do you enforce per-tenant rate limits?", "How do you handle poison messages?"),
            expected_signals=("Idempotency keys", "Backpressure", "Dead-letter queues", "Observability"),
        ),
        InterviewQuestion(
            question_id="sys-002",
            prompt="Design a rate limiter for a public API gateway deployed across multiple regions.",
            competency="system_design",
            stage=InterviewStage.SYSTEM_DESIGN,
            difficulty=DifficultyLevel.STAFF,
            duration_minutes=25,
            tags=("distributed", "caching", "latency", "consistency"),
            follow_ups=("How do you tolerate Redis partition?", "Token bucket vs sliding window?"),
            expected_signals=("Consistency trade-offs", "Fail-open strategy", "Clock skew awareness"),
        ),
        InterviewQuestion(
            question_id="cod-001",
            prompt="Implement an LRU cache supporting O(1) get and put with optional TTL expiration.",
            competency="coding_fundamentals",
            stage=InterviewStage.CODING,
            difficulty=DifficultyLevel.MID,
            duration_minutes=20,
            tags=("python", "data-structures", "algorithms"),
            follow_ups=("How would you make it thread-safe?", "How do you bound memory?"),
            expected_signals=("Clean data structure choice", "Edge-case tests", "Complexity analysis"),
        ),
        InterviewQuestion(
            question_id="cod-002",
            prompt="Build a streaming log parser that detects anomalous error-rate spikes over rolling windows.",
            competency="coding_fundamentals",
            stage=InterviewStage.CODING,
            difficulty=DifficultyLevel.SENIOR,
            duration_minutes=25,
            tags=("python", "streaming", "observability"),
            follow_ups=("How do you handle late-arriving timestamps?", "What about malformed lines?"),
            expected_signals=("Memory efficiency", "Graceful error handling", "Clear modularity"),
        ),
        InterviewQuestion(
            question_id="tech-001",
            prompt="Walk through how database indexing affects both read latency and write amplification.",
            competency="data_modeling",
            stage=InterviewStage.TECHNICAL_SCREEN,
            difficulty=DifficultyLevel.MID,
            duration_minutes=10,
            tags=("sql", "postgresql", "performance"),
            follow_ups=("When would you choose a partial index?", "How do you diagnose a sequential scan?"),
            expected_signals=("B-tree mechanics", "Composite column order", "EXPLAIN analysis"),
        ),
        InterviewQuestion(
            question_id="tech-002",
            prompt="Explain how you design backward-compatible schema migrations for zero-downtime deploys.",
            competency="data_modeling",
            stage=InterviewStage.TECHNICAL_SCREEN,
            difficulty=DifficultyLevel.SENIOR,
            duration_minutes=12,
            tags=("sql", "migrations", "reliability"),
            follow_ups=("How do you backfill 500M rows safely?", "When is it safe to drop a column?"),
            expected_signals=("Expand-contract pattern", "Lock awareness", "Rollback plan"),
        ),
        InterviewQuestion(
            question_id="hm-001",
            prompt="How do you prioritize competing roadmap requests, tech debt, and urgent customer bugs?",
            competency="product_sense",
            stage=InterviewStage.HIRING_MANAGER,
            difficulty=DifficultyLevel.SENIOR,
            duration_minutes=10,
            tags=("prioritization", "leadership", "roadmap"),
            follow_ups=("How do you communicate what gets cut?", "Give a metric that changed your call."),
            expected_signals=("Explicit rubric", "Customer empathy", "Clear trade-off framing"),
        ),
        InterviewQuestion(
            question_id="hm-002",
            prompt="Tell me about mentoring an engineer who was struggling to meet expectations.",
            competency="mentorship",
            stage=InterviewStage.HIRING_MANAGER,
            difficulty=DifficultyLevel.STAFF,
            duration_minutes=10,
            tags=("leadership", "coaching", "teamwork"),
            follow_ups=("How did you set concrete milestones?", "What was the outcome?"),
            expected_signals=("Direct timely feedback", "Actionable growth plan", "Fair calibration"),
        ),
        InterviewQuestion(
            question_id="scr-001",
            prompt="What kind of technical problems energize you most, and what scope are you targeting next?",
            competency="role_alignment",
            stage=InterviewStage.RECRUITER_SCREEN,
            difficulty=DifficultyLevel.JUNIOR,
            duration_minutes=6,
            tags=("motivation", "career", "screening"),
            follow_ups=("What team size fits you best?", "What constraints matter for your next role?"),
            expected_signals=("Specific role interest", "Realistic expectations", "Clear motivation"),
        ),
    )


@dataclass(frozen=True)
class QuestionQuery:
    """Filter criteria for selecting questions from a bank."""

    stage: InterviewStage | None = None
    competencies: tuple[str, ...] = ()
    difficulty: DifficultyLevel | None = None
    required_tags: tuple[str, ...] = ()
    preferred_tags: tuple[str, ...] = ()
    exclude_ids: tuple[str, ...] = ()


class QuestionBank:
    """Searchable registry of structured interview questions."""

    def __init__(self, questions: Iterable[InterviewQuestion] | None = None) -> None:
        self._questions: dict[str, InterviewQuestion] = {}
        seed = _default_questions() if questions is None else tuple(questions)
        for q in seed:
            self.add(q)

    def add(self, question: InterviewQuestion) -> None:
        """Register or replace a question by its identifier."""
        self._questions[question.question_id] = question

    def get(self, question_id: str) -> InterviewQuestion | None:
        return self._questions.get(question_id)

    def all_questions(self) -> tuple[InterviewQuestion, ...]:
        return tuple(self._questions.values())

    def competencies(self) -> tuple[str, ...]:
        return tuple(sorted({q.competency for q in self._questions.values()}))

    def search(self, query: QuestionQuery) -> list[InterviewQuestion]:
        """Return matching questions ordered by preferred-tag overlap then ID."""
        comp_filter = {c.strip().lower() for c in query.competencies}
        req_tags = {t.strip().lower() for t in query.required_tags}
        pref_tags = {t.strip().lower() for t in query.preferred_tags}
        excluded = set(query.exclude_ids)

        matches: list[tuple[int, InterviewQuestion]] = []
        for q in self._questions.values():
            if q.question_id in excluded:
                continue
            if query.stage is not None and q.stage != query.stage:
                continue
            if query.difficulty is not None and q.difficulty != query.difficulty:
                continue
            if comp_filter and q.competency.lower() not in comp_filter:
                continue
            q_tags = {t.lower() for t in q.tags}
            if req_tags and not req_tags.issubset(q_tags):
                continue
            overlap = len(q_tags & pref_tags)
            matches.append((overlap, q))

        matches.sort(key=lambda pair: (-pair[0], pair[1].question_id))
        return [q for _, q in matches]

    def pick_for_competencies(
        self,
        stage: InterviewStage,
        competencies: Sequence[str],
        per_competency: int = 1,
    ) -> list[InterviewQuestion]:
        """Select up to ``per_competency`` questions for each target competency."""
        selected: list[InterviewQuestion] = []
        used: set[str] = set()
        for comp in competencies:
            found = self.search(
                QuestionQuery(stage=stage, competencies=(comp,), exclude_ids=tuple(used))
            )
            for q in found[:per_competency]:
                selected.append(q)
                used.add(q.question_id)
        return selected
