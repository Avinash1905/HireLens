"""ATS candidate stage state machine and core application models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Mapping


class ApplicationStage(str, Enum):
    """Lifecycle stages for a candidate application in the ATS pipeline."""

    APPLIED = "applied"
    SCREENING = "screening"
    PHONE_SCREEN = "phone_screen"
    TECHNICAL = "technical"
    ONSITE = "onsite"
    OFFER = "offer"
    HIRED = "hired"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


TERMINAL_STAGES: frozenset[ApplicationStage] = frozenset(
    {
        ApplicationStage.HIRED,
        ApplicationStage.REJECTED,
        ApplicationStage.WITHDRAWN,
    }
)

DEFAULT_TRANSITIONS: dict[ApplicationStage, frozenset[ApplicationStage]] = {
    ApplicationStage.APPLIED: frozenset(
        {ApplicationStage.SCREENING, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.SCREENING: frozenset(
        {ApplicationStage.PHONE_SCREEN, ApplicationStage.TECHNICAL, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.PHONE_SCREEN: frozenset(
        {ApplicationStage.TECHNICAL, ApplicationStage.ONSITE, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.TECHNICAL: frozenset(
        {ApplicationStage.ONSITE, ApplicationStage.OFFER, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.ONSITE: frozenset(
        {ApplicationStage.OFFER, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.OFFER: frozenset(
        {ApplicationStage.HIRED, ApplicationStage.REJECTED, ApplicationStage.WITHDRAWN}
    ),
    ApplicationStage.HIRED: frozenset(),
    ApplicationStage.REJECTED: frozenset(),
    ApplicationStage.WITHDRAWN: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when an application attempts a disallowed stage transition."""


@dataclass(frozen=True)
class StageTransition:
    """Immutable record of a stage change on a candidate application."""

    from_stage: ApplicationStage
    to_stage: ApplicationStage
    actor: str
    occurred_at: datetime
    reason: str = ""
    metadata: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize transition event to a plain dictionary."""
        return {
            "from_stage": self.from_stage.value,
            "to_stage": self.to_stage.value,
            "actor": self.actor,
            "occurred_at": self.occurred_at.isoformat(),
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@dataclass
class Application:
    """Mutable candidate application tracked across ATS stages."""

    application_id: str
    candidate_id: str
    job_id: str
    source: str
    stage: ApplicationStage = ApplicationStage.APPLIED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[StageTransition] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.application_id.strip():
            raise ValueError("application_id must be non-empty")
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if not self.job_id.strip():
            raise ValueError("job_id must be non-empty")

    @property
    def is_terminal(self) -> bool:
        """Return True if the application is in a terminal stage."""
        return self.stage in TERMINAL_STAGES

    def stage_entered_at(self, stage: ApplicationStage | None = None) -> datetime:
        """Return the timestamp when the application entered the given or current stage."""
        target = stage or self.stage
        for event in reversed(self.history):
            if event.to_stage is target:
                return event.occurred_at
        return self.created_at

    def to_dict(self) -> dict[str, object]:
        """Serialize application state and transition history."""
        return {
            "application_id": self.application_id,
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "source": self.source,
            "stage": self.stage.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "tags": sorted(self.tags),
            "history": [t.to_dict() for t in self.history],
            "metadata": dict(self.metadata),
        }


class PipelineStateMachine:
    """Enforces allowed stage transitions and records transition audit events."""

    def __init__(
        self,
        transitions: Mapping[ApplicationStage, frozenset[ApplicationStage]] | None = None,
    ) -> None:
        self._transitions: dict[ApplicationStage, frozenset[ApplicationStage]] = dict(
            transitions or DEFAULT_TRANSITIONS
        )

    def allowed_next(self, stage: ApplicationStage) -> frozenset[ApplicationStage]:
        """Return the set of valid destination stages from the given stage."""
        return self._transitions.get(stage, frozenset())

    def can_transition(self, from_stage: ApplicationStage, to_stage: ApplicationStage) -> bool:
        """Return True when transitioning from from_stage to to_stage is allowed."""
        return to_stage in self.allowed_next(from_stage)

    def transition(
        self,
        application: Application,
        to_stage: ApplicationStage,
        actor: str,
        reason: str = "",
        occurred_at: datetime | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> StageTransition:
        """Transition an application to a new stage or raise InvalidTransitionError."""
        if not actor.strip():
            raise ValueError("actor must be non-empty")
        if not self.can_transition(application.stage, to_stage):
            raise InvalidTransitionError(
                f"Cannot transition application '{application.application_id}' "
                f"from {application.stage.value} to {to_stage.value}."
            )
        if to_stage is ApplicationStage.REJECTED and not reason.strip():
            raise ValueError("reason is required when rejecting an application")

        timestamp = occurred_at or datetime.now(timezone.utc)
        event = StageTransition(
            from_stage=application.stage,
            to_stage=to_stage,
            actor=actor,
            occurred_at=timestamp,
            reason=reason,
            metadata=dict(metadata or {}),
        )
        application.stage = to_stage
        application.updated_at = timestamp
        application.history.append(event)
        return event
