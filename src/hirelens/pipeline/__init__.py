"""Recruiting pipeline package for HireLens ATS workflows and analytics."""

from .base import (
    Application,
    ApplicationStage,
    InvalidTransitionError,
    PipelineStateMachine,
    StageTransition,
    TERMINAL_STAGES,
)

__all__ = [
    "Application",
    "ApplicationStage",
    "InvalidTransitionError",
    "PipelineStateMachine",
    "StageTransition",
    "TERMINAL_STAGES",
]
