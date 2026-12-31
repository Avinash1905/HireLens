"""Priority job and notification queue with retries and dead-lettering."""

from __future__ import annotations

import heapq
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Mapping


class JobStatus(str, Enum):
    """Lifecycle status of a queued background job."""

    PENDING = "pending"
    COMPLETED = "completed"
    RETRYING = "retrying"
    DEAD_LETTER = "dead_letter"


@dataclass(order=False)
class QueuedJob:
    """Single unit of asynchronous notification or pipeline work."""

    job_type: str
    payload: Mapping[str, Any]
    priority: int = 5
    max_attempts: int = 3
    idempotency_key: str | None = None
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    attempts: int = 0
    status: JobStatus = JobStatus.PENDING
    available_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize job metadata to a plain dictionary."""
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "priority": self.priority,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "status": self.status.value,
            "available_at": self.available_at.isoformat(),
            "last_error": self.last_error,
        }


class JobQueue:
    """Priority-aware queue supporting idempotency, backoff retries, and dead-lettering."""

    def __init__(self, base_backoff_seconds: float = 15.0) -> None:
        if base_backoff_seconds < 0.0:
            raise ValueError("base_backoff_seconds must be non-negative")
        self.base_backoff_seconds = base_backoff_seconds
        self._heap: list[tuple[int, datetime, int, QueuedJob]] = []
        self._seq = 0
        self._seen_keys: set[str] = set()
        self._handlers: dict[str, Callable[[QueuedJob], Any]] = {}
        self.completed: list[QueuedJob] = []
        self.dead_letters: list[QueuedJob] = []

    def register_handler(self, job_type: str, handler: Callable[[QueuedJob], Any]) -> None:
        """Register a processor callback for a given job_type."""
        self._handlers[job_type] = handler

    def enqueue(
        self,
        job_type: str,
        payload: Mapping[str, Any],
        priority: int = 5,
        max_attempts: int = 3,
        delay_seconds: float = 0.0,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> QueuedJob | None:
        """Enqueue a new job; return None if suppressed by idempotency_key."""
        if idempotency_key is not None:
            if idempotency_key in self._seen_keys:
                return None
            self._seen_keys.add(idempotency_key)

        timestamp = (now or datetime.now(timezone.utc)) + timedelta(seconds=max(0.0, delay_seconds))
        job = QueuedJob(
            job_type=job_type,
            payload=dict(payload),
            priority=priority,
            max_attempts=max(1, max_attempts),
            idempotency_key=idempotency_key,
            available_at=timestamp,
        )
        self._push(job)
        return job

    def _push(self, job: QueuedJob) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (job.priority, job.available_at, self._seq, job))

    def process_next(self, now: datetime | None = None) -> QueuedJob | None:
        """Execute the highest-priority ready job, or return None if none are due."""
        current = now or datetime.now(timezone.utc)
        deferred: list[tuple[int, datetime, int, QueuedJob]] = []
        selected: QueuedJob | None = None

        while self._heap:
            item = heapq.heappop(self._heap)
            if item[3].available_at <= current:
                selected = item[3]
                break
            deferred.append(item)

        for item in deferred:
            heapq.heappush(self._heap, item)

        if selected is None:
            return None

        selected.attempts += 1
        handler = self._handlers.get(selected.job_type)
        if handler is None:
            selected.last_error = f"No handler registered for job_type '{selected.job_type}'"
            self._handle_failure(selected, current)
            return selected

        try:
            handler(selected)
            selected.status = JobStatus.COMPLETED
            selected.last_error = None
            self.completed.append(selected)
        except Exception as exc:  # noqa: BLE001 - capture worker failures for retry
            selected.last_error = f"{type(exc).__name__}: {exc}"
            self._handle_failure(selected, current)
        return selected

    def _handle_failure(self, job: QueuedJob, now: datetime) -> None:
        if job.attempts >= job.max_attempts:
            job.status = JobStatus.DEAD_LETTER
            self.dead_letters.append(job)
            return
        delay = self.base_backoff_seconds * (2 ** (job.attempts - 1))
        job.status = JobStatus.RETRYING
        job.available_at = now + timedelta(seconds=delay)
        self._push(job)

    def drain(self, now: datetime | None = None, limit: int = 1000) -> list[QueuedJob]:
        """Process up to limit currently due jobs and return them."""
        processed: list[QueuedJob] = []
        for _ in range(max(0, limit)):
            job = self.process_next(now=now)
            if job is None:
                break
            processed.append(job)
        return processed

    def requeue_dead_letters(self, now: datetime | None = None) -> int:
        """Reset dead-lettered jobs back to PENDING for manual replay."""
        current = now or datetime.now(timezone.utc)
        count = len(self.dead_letters)
        while self.dead_letters:
            job = self.dead_letters.pop(0)
            job.attempts = 0
            job.status = JobStatus.PENDING
            job.available_at = current
            self._push(job)
        return count

    def stats(self) -> dict[str, int]:
        """Return queue depth and completion counters."""
        return {
            "pending": len(self._heap),
            "completed": len(self.completed),
            "dead_letter": len(self.dead_letters),
        }
