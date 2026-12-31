"""Tamper-evident SHA-256 hash-chained audit log for hiring operations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable record within the hash-chained audit log."""

    sequence: int
    timestamp: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    payload: Mapping[str, Any]
    prev_hash: str
    entry_hash: str

    def compute_expected_hash(self) -> str:
        """Recompute the canonical SHA-256 digest for this entry."""
        canonical = json.dumps(
            {
                "sequence": self.sequence,
                "timestamp": self.timestamp,
                "actor": self.actor,
                "action": self.action,
                "resource_type": self.resource_type,
                "resource_id": self.resource_id,
                "payload": self.payload,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit entry into a plain dictionary."""
        return {
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


@dataclass(frozen=True)
class IntegrityCheckResult:
    """Outcome of verifying the complete hash chain of an audit log."""

    valid: bool
    checked_count: int
    broken_at_sequence: int | None = None
    reason: str = ""


class HashChainedAuditLog:
    """Append-only audit log with SHA-256 chain linking and tamper verification."""

    def __init__(self, genesis_hash: str = GENESIS_HASH) -> None:
        self.genesis_hash = genesis_hash
        self._entries: list[AuditEntry] = []

    @property
    def head_hash(self) -> str:
        """Return the latest entry hash, or genesis hash when empty."""
        return self._entries[-1].entry_hash if self._entries else self.genesis_hash

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        """Return an immutable snapshot of all logged entries."""
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def append(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        payload: Mapping[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> AuditEntry:
        """Append a newly hashed entry linked to the previous entry hash."""
        if not actor.strip() or not action.strip():
            raise ValueError("actor and action must be non-empty")
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        seq = len(self._entries)
        prev_hash = self.head_hash
        data = dict(payload or {})
        draft = AuditEntry(
            sequence=seq,
            timestamp=ts,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            payload=data,
            prev_hash=prev_hash,
            entry_hash="",
        )
        entry_hash = draft.compute_expected_hash()
        final = AuditEntry(
            sequence=seq,
            timestamp=ts,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            payload=data,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(final)
        return final

    def verify(self) -> IntegrityCheckResult:
        """Verify sequential numbering, chain links, and SHA-256 digests."""
        expected_prev = self.genesis_hash
        for idx, entry in enumerate(self._entries):
            if entry.sequence != idx:
                return IntegrityCheckResult(False, idx, entry.sequence, "Sequence number mismatch.")
            if entry.prev_hash != expected_prev:
                return IntegrityCheckResult(False, idx, entry.sequence, "Broken prev_hash chain link.")
            if entry.compute_expected_hash() != entry.entry_hash:
                return IntegrityCheckResult(False, idx, entry.sequence, "Entry content hash mismatch.")
            expected_prev = entry.entry_hash
        return IntegrityCheckResult(True, len(self._entries), None, "Chain verified.")

    def query(
        self,
        actor: str | None = None,
        action: str | None = None,
        resource_id: str | None = None,
    ) -> list[AuditEntry]:
        """Return entries matching all provided filter criteria."""
        return [
            e
            for e in self._entries
            if (actor is None or e.actor == actor)
            and (action is None or e.action == action)
            and (resource_id is None or e.resource_id == resource_id)
        ]

    def to_jsonl(self) -> str:
        """Serialize all audit entries as newline-delimited JSON."""
        return "\n".join(json.dumps(e.to_dict(), sort_keys=True) for e in self._entries)

    @classmethod
    def from_jsonl(cls, content: str, genesis_hash: str = GENESIS_HASH) -> HashChainedAuditLog:
        """Reconstruct a HashChainedAuditLog from JSONL text."""
        log = cls(genesis_hash=genesis_hash)
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            log._entries.append(
                AuditEntry(
                    sequence=int(raw["sequence"]),
                    timestamp=str(raw["timestamp"]),
                    actor=str(raw["actor"]),
                    action=str(raw["action"]),
                    resource_type=str(raw["resource_type"]),
                    resource_id=str(raw["resource_id"]),
                    payload=dict(raw.get("payload", {})),
                    prev_hash=str(raw["prev_hash"]),
                    entry_hash=str(raw["entry_hash"]),
                )
            )
        return log
