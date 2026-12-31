"""Dependency-resolved DAG workflow orchestrator for hiring automations."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class StepStatus(str, Enum):
    """Execution state for an individual workflow node."""

    PENDING = "pending"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class CycleDetectedError(ValueError):
    """Raised when a workflow DAG contains a circular dependency."""


@dataclass(frozen=True)
class WorkflowStep:
    """Single task node inside a hiring automation DAG."""

    step_id: str
    handler: Callable[[dict[str, Any]], Any]
    depends_on: tuple[str, ...] = ()
    retries: int = 0
    condition: Callable[[Mapping[str, Any]], bool] | None = None

    def __post_init__(self) -> None:
        if not self.step_id.strip():
            raise ValueError("step_id must be non-empty")
        if self.retries < 0:
            raise ValueError("retries must be non-negative")


@dataclass(frozen=True)
class StepExecutionRecord:
    """Captured result and timing metadata for a single executed step."""

    step_id: str
    status: StepStatus
    attempts: int
    duration_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize step execution record."""
        return {
            "step_id": self.step_id,
            "status": self.status.value,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 3),
            "error": self.error,
        }


@dataclass(frozen=True)
class WorkflowRunResult:
    """Full summary of a DAG workflow execution."""

    succeeded: bool
    context: dict[str, Any]
    steps: tuple[StepExecutionRecord, ...]
    outputs: dict[str, Any] = field(default_factory=dict)

    @property
    def failed_steps(self) -> list[str]:
        """Return identifiers of steps that ended in FAILED status."""
        return [s.step_id for s in self.steps if s.status is StepStatus.FAILED]

    def to_dict(self) -> dict[str, object]:
        """Serialize workflow execution trace."""
        return {
            "succeeded": self.succeeded,
            "failed_steps": self.failed_steps,
            "steps": [s.to_dict() for s in self.steps],
        }


class HiringWorkflowDAG:
    """Validates and executes a directed acyclic graph of recruiting workflow steps."""

    def __init__(self) -> None:
        self._steps: dict[str, WorkflowStep] = {}

    def add_step(self, step: WorkflowStep) -> None:
        """Register a step in the workflow graph."""
        if step.step_id in self._steps:
            raise ValueError(f"Duplicate step_id: {step.step_id}")
        self._steps[step.step_id] = step

    def validate(self) -> list[list[str]]:
        """Validate dependencies and return topological execution layers."""
        for step in self._steps.values():
            for dep in step.depends_on:
                if dep not in self._steps:
                    raise KeyError(f"Step '{step.step_id}' depends on unknown step '{dep}'")

        in_degree: dict[str, int] = {sid: len(s.depends_on) for sid, s in self._steps.items()}
        dependents: dict[str, list[str]] = {sid: [] for sid in self._steps}
        for sid, step in self._steps.items():
            for dep in step.depends_on:
                dependents[dep].append(sid)

        ready = deque(sorted(sid for sid, deg in in_degree.items() if deg == 0))
        layers: list[list[str]] = []
        visited = 0

        while ready:
            layer = list(ready)
            ready.clear()
            layers.append(layer)
            visited += len(layer)
            next_layer: list[str] = []
            for sid in layer:
                for child in dependents[sid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_layer.append(child)
            ready.extend(sorted(next_layer))

        if visited != len(self._steps):
            raise CycleDetectedError("Workflow DAG contains a dependency cycle.")
        return layers

    def run(self, initial_context: Mapping[str, Any] | None = None) -> WorkflowRunResult:
        """Execute all workflow steps in topological order with retries and skips."""
        layers = self.validate()
        context: dict[str, Any] = dict(initial_context or {})
        outputs: dict[str, Any] = {}
        statuses: dict[str, StepStatus] = {}
        records: list[StepExecutionRecord] = []

        for layer in layers:
            for sid in layer:
                step = self._steps[sid]
                if any(statuses.get(dep) is StepStatus.FAILED for dep in step.depends_on):
                    statuses[sid] = StepStatus.SKIPPED
                    records.append(StepExecutionRecord(sid, StepStatus.SKIPPED, 0, 0.0, "upstream_failed"))
                    continue
                if step.condition is not None and not step.condition(context):
                    statuses[sid] = StepStatus.SKIPPED
                    records.append(StepExecutionRecord(sid, StepStatus.SKIPPED, 0, 0.0, "condition_false"))
                    continue

                started = time.perf_counter()
                attempts = 0
                last_error: str | None = None
                completed = False
                while attempts <= step.retries:
                    attempts += 1
                    try:
                        outputs[sid] = step.handler(context)
                        completed = True
                        break
                    except Exception as exc:  # noqa: BLE001 - capture step failures for trace
                        last_error = f"{type(exc).__name__}: {exc}"

                duration_ms = (time.perf_counter() - started) * 1000.0
                status = StepStatus.COMPLETED if completed else StepStatus.FAILED
                statuses[sid] = status
                records.append(
                    StepExecutionRecord(
                        step_id=sid,
                        status=status,
                        attempts=attempts,
                        duration_ms=duration_ms,
                        error=None if completed else last_error,
                    )
                )

        succeeded = all(s.status is not StepStatus.FAILED for s in records)
        return WorkflowRunResult(
            succeeded=succeeded,
            context=context,
            steps=tuple(records),
            outputs=outputs,
        )
