"""Bulk CSV and JSONL exporter with PII redaction and formula-injection guards."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .base import Application

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
DEFAULT_PII_FIELDS = frozenset({"email", "phone", "full_name", "address", "ssn", "candidate_name"})


@dataclass(frozen=True)
class ExportOptions:
    """Configuration controlling bulk export format, fields, and sanitization."""

    format: str = "csv"
    columns: tuple[str, ...] | None = None
    redact_pii: bool = True
    pii_fields: frozenset[str] = DEFAULT_PII_FIELDS
    sanitize_csv_formulas: bool = True
    redaction_salt: str = ""

    def __post_init__(self) -> None:
        if self.format not in ("csv", "jsonl"):
            raise ValueError(f"Unsupported export format: {self.format}")


@dataclass(frozen=True)
class ExportBundle:
    """Serialized export payload alongside integrity digest and row counts."""

    format: str
    content: str
    row_count: int
    columns: tuple[str, ...]
    sha256: str
    redacted_fields: tuple[str, ...]

    def to_metadata(self) -> dict[str, object]:
        """Return non-content summary metadata for audit logging."""
        return {
            "format": self.format,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "sha256": self.sha256,
            "byte_size": len(self.content.encode("utf-8")),
            "redacted_fields": list(self.redacted_fields),
        }


def _pseudonymize(value: object, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()[:10]
    return f"REDACTED_{digest}"


def _sanitize_cell(value: object) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def application_to_row(app: Application) -> dict[str, Any]:
    """Flatten an Application record into an export-friendly dictionary."""
    row: dict[str, Any] = {
        "application_id": app.application_id,
        "candidate_id": app.candidate_id,
        "job_id": app.job_id,
        "source": app.source,
        "stage": app.stage.value,
        "created_at": app.created_at.isoformat(),
        "updated_at": app.updated_at.isoformat(),
        "transition_count": len(app.history),
        "tags": ",".join(sorted(app.tags)),
    }
    for key, value in app.metadata.items():
        if key not in row:
            row[key] = value
    return row


class BulkExportBuilder:
    """Serializes arbitrary tabular records or Applications into safe CSV or JSONL."""

    def export_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        options: ExportOptions | None = None,
    ) -> ExportBundle:
        """Render rows according to ExportOptions and return an ExportBundle."""
        opts = options or ExportOptions()
        columns = self._resolve_columns(rows, opts.columns)
        redacted_used: set[str] = set()
        normalized: list[dict[str, Any]] = []

        for raw in rows:
            clean: dict[str, Any] = {}
            for col in columns:
                val = raw.get(col)
                if opts.redact_pii and col.lower() in opts.pii_fields and val is not None and str(val) != "":
                    val = _pseudonymize(val, opts.redaction_salt)
                    redacted_used.add(col)
                clean[col] = val
            normalized.append(clean)

        if opts.format == "jsonl":
            content = "\n".join(json.dumps(r, sort_keys=True, default=str) for r in normalized)
        else:
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for row in normalized:
                if opts.sanitize_csv_formulas:
                    writer.writerow({k: _sanitize_cell(v) for k, v in row.items()})
                else:
                    writer.writerow({k: "" if v is None else v for k, v in row.items()})
            content = buffer.getvalue()

        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return ExportBundle(
            format=opts.format,
            content=content,
            row_count=len(normalized),
            columns=columns,
            sha256=digest,
            redacted_fields=tuple(sorted(redacted_used)),
        )

    def export_applications(
        self,
        applications: Sequence[Application],
        options: ExportOptions | None = None,
    ) -> ExportBundle:
        """Flatten and export a sequence of Application objects."""
        rows = [application_to_row(app) for app in applications]
        return self.export_rows(rows, options=options)

    @staticmethod
    def _resolve_columns(
        rows: Sequence[Mapping[str, Any]],
        explicit: tuple[str, ...] | None,
    ) -> tuple[str, ...]:
        if explicit is not None:
            return explicit
        seen: list[str] = []
        seen_set: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen_set:
                    seen_set.add(key)
                    seen.append(key)
        return tuple(seen)
