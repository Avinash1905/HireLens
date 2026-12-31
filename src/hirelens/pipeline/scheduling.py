"""Interview availability slot finder and balanced panel scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Mapping, Sequence


@dataclass(frozen=True)
class TimeSlot:
    """Half-open time interval [start, end) for availability or booking."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError("TimeSlot end must be strictly after start")

    @property
    def duration_minutes(self) -> int:
        """Slot length in whole minutes."""
        return int((self.end - self.start).total_seconds() // 60)

    def overlaps(self, other: TimeSlot) -> bool:
        """Return True if two half-open intervals overlap."""
        return self.start < other.end and other.start < self.end

    def intersect(self, other: TimeSlot) -> TimeSlot | None:
        """Return overlapping interval or None when disjoint."""
        start = max(self.start, other.start)
        end = min(self.end, other.end)
        return TimeSlot(start=start, end=end) if end > start else None

    def pad(self, buffer_minutes: int) -> TimeSlot:
        """Expand both boundaries by buffer_minutes."""
        delta = timedelta(minutes=max(0, buffer_minutes))
        return TimeSlot(start=self.start - delta, end=self.end + delta)


@dataclass(frozen=True)
class ParticipantSchedule:
    """Candidate or interviewer availability and existing bookings."""

    participant_id: str
    availability: tuple[TimeSlot, ...]
    busy: tuple[TimeSlot, ...] = ()
    role: str = "interviewer"
    weekly_load: int = 0


@dataclass(frozen=True)
class ScheduledInterview:
    """Confirmed interview slot assignment across candidate and interviewers."""

    candidate_id: str
    interviewer_ids: tuple[str, ...]
    slot: TimeSlot
    score: float

    def to_dict(self) -> dict[str, object]:
        """Serialize booking details into a plain dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "interviewer_ids": list(self.interviewer_ids),
            "start": self.slot.start.isoformat(),
            "end": self.slot.end.isoformat(),
            "duration_minutes": self.slot.duration_minutes,
            "score": round(self.score, 3),
        }


def merge_slots(slots: Sequence[TimeSlot]) -> list[TimeSlot]:
    """Merge overlapping or adjacent time slots in chronological order."""
    if not slots:
        return []
    ordered = sorted(slots, key=lambda s: (s.start, s.end))
    merged = [ordered[0]]
    for current in ordered[1:]:
        prev = merged[-1]
        if current.start <= prev.end:
            merged[-1] = TimeSlot(start=prev.start, end=max(prev.end, current.end))
        else:
            merged.append(current)
    return merged


def subtract_busy(
    availability: Sequence[TimeSlot],
    busy: Sequence[TimeSlot],
    buffer_minutes: int = 0,
) -> list[TimeSlot]:
    """Return free intervals after subtracting padded busy blocks."""
    free = merge_slots(availability)
    blocked = merge_slots([b.pad(buffer_minutes) for b in busy])
    for block in blocked:
        updated: list[TimeSlot] = []
        for slot in free:
            if not slot.overlaps(block):
                updated.append(slot)
                continue
            if slot.start < block.start:
                updated.append(TimeSlot(start=slot.start, end=block.start))
            if block.end < slot.end:
                updated.append(TimeSlot(start=block.end, end=slot.end))
        free = updated
    return free


def intersect_slot_lists(lists: Sequence[Sequence[TimeSlot]]) -> list[TimeSlot]:
    """Compute the common intersection across multiple sorted slot collections."""
    if not lists:
        return []
    common = merge_slots(lists[0])
    for current_list in lists[1:]:
        next_common: list[TimeSlot] = []
        merged_current = merge_slots(current_list)
        for a in common:
            for b in merged_current:
                overlap = a.intersect(b)
                if overlap is not None:
                    next_common.append(overlap)
        common = merge_slots(next_common)
        if not common:
            return []
    return common


class InterviewScheduler:
    """Finds candidate-interviewer overlaps and assigns load-balanced interview slots."""

    def __init__(self, step_minutes: int = 15, buffer_minutes: int = 10) -> None:
        if step_minutes < 5:
            raise ValueError("step_minutes must be at least 5")
        self.step_minutes = step_minutes
        self.buffer_minutes = max(0, buffer_minutes)

    def find_common_slots(
        self,
        participants: Sequence[ParticipantSchedule],
        duration_minutes: int,
        limit: int = 10,
    ) -> list[TimeSlot]:
        """Return candidate discrete interview slots available to every participant."""
        if duration_minutes <= 0:
            raise ValueError("duration_minutes must be positive")
        if not participants:
            return []

        free_lists = [
            subtract_busy(p.availability, p.busy, self.buffer_minutes)
            for p in participants
        ]
        windows = intersect_slot_lists(free_lists)
        duration = timedelta(minutes=duration_minutes)
        step = timedelta(minutes=self.step_minutes)
        results: list[TimeSlot] = []

        for window in windows:
            cursor = window.start
            while cursor + duration <= window.end:
                results.append(TimeSlot(start=cursor, end=cursor + duration))
                if len(results) >= limit:
                    return results
                cursor += step
        return results

    def schedule_best_panel(
        self,
        candidate: ParticipantSchedule,
        interviewers: Sequence[ParticipantSchedule],
        duration_minutes: int,
        panel_size: int = 1,
        extra_load: Mapping[str, int] | None = None,
    ) -> ScheduledInterview | None:
        """Choose the earliest well-balanced interviewer panel slot."""
        if panel_size < 1 or len(interviewers) < panel_size:
            return None
        load_map = extra_load or {}
        ranked = sorted(
            interviewers,
            key=lambda p: (p.weekly_load + load_map.get(p.participant_id, 0), p.participant_id),
        )
        # Try combinations greedily favoring lowest-load interviewers first
        best: ScheduledInterview | None = None
        for idx in range(len(ranked) - panel_size + 1):
            panel = ranked[idx : idx + panel_size]
            slots = self.find_common_slots([candidate, *panel], duration_minutes, limit=1)
            if not slots:
                continue
            avg_load = sum(p.weekly_load + load_map.get(p.participant_id, 0) for p in panel) / panel_size
            # Prefer lower load, breaking ties by earlier start time
            score = round(100.0 - (avg_load * 5.0), 3)
            proposal = ScheduledInterview(
                candidate_id=candidate.participant_id,
                interviewer_ids=tuple(p.participant_id for p in panel),
                slot=slots[0],
                score=score,
            )
            if best is None or (proposal.score, -proposal.slot.start.timestamp()) > (
                best.score,
                -best.slot.start.timestamp(),
            ):
                best = proposal
        return best
