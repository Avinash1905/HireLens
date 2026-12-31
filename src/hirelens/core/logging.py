"""Structured logging, correlation context propagation, and PII redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

_CORRELATION_VAR: ContextVar[dict[str, Any] | None] = ContextVar("hirelens_correlation_context", default=None)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_SENSITIVE_KEYS = frozenset({"api_key", "authorization", "password", "secret", "token", "ssn"})


def get_context() -> dict[str, Any]:
    """Return a shallow copy of the active correlation context."""
    current = _CORRELATION_VAR.get()
    return dict(current) if current else {}


def clear_context() -> None:
    """Reset the correlation context for the current execution scope."""
    _CORRELATION_VAR.set(None)


def ensure_request_id() -> str:
    """Return the active request ID or generate and bind a new one."""
    ctx = get_context()
    req_id = ctx.get("request_id")
    if isinstance(req_id, str) and req_id:
        return req_id
    req_id = uuid.uuid4().hex
    ctx["request_id"] = req_id
    _CORRELATION_VAR.set(ctx)
    return req_id


@contextmanager
def bind_context(**fields: Any) -> Iterator[dict[str, Any]]:
    """Temporarily merge structured fields into the active correlation context."""
    previous = _CORRELATION_VAR.get()
    merged = dict(previous) if previous else {}
    merged.update({k: v for k, v in fields.items() if v is not None})
    token = _CORRELATION_VAR.set(merged)
    try:
        yield dict(merged)
    finally:
        _CORRELATION_VAR.reset(token)


def redact_text(text: str) -> str:
    """Mask email addresses and phone-like strings in log messages."""
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    return _PHONE_RE.sub("[PHONE]", masked)


def redact_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact sensitive keys and PII values in structured payloads."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        if key.lower() in _SENSITIVE_KEYS:
            result[key] = "***"
        elif isinstance(value, dict):
            result[key] = redact_mapping(value)
        elif isinstance(value, str):
            result[key] = redact_text(value)
        else:
            result[key] = value
    return result


class ContextFilter(logging.Filter):
    """Attach active correlation fields to every emitted LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = get_context()
        setattr(record, "correlation_context", ctx)
        return True


class RedactingFilter(logging.Filter):
    """Scrub emails, phone numbers, and secret keys from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            setattr(record, "structured_fields", redact_mapping(extra_fields))
        return True


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON documents."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        ctx = getattr(record, "correlation_context", None)
        if isinstance(ctx, dict) and ctx:
            payload["context"] = ctx
        fields = getattr(record, "structured_fields", None)
        if isinstance(fields, dict) and fields:
            payload["fields"] = fields
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleLogFormatter(logging.Formatter):
    """Human-readable single-line formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%H:%M:%S")
        base = f"{ts} {record.levelname:<7} [{record.name}] {record.getMessage()}"
        ctx = getattr(record, "correlation_context", None)
        fields = getattr(record, "structured_fields", None)
        extras: list[str] = []
        if isinstance(ctx, dict):
            extras.extend(f"{k}={v}" for k, v in ctx.items())
        if isinstance(fields, dict):
            extras.extend(f"{k}={v}" for k, v in fields.items())
        if extras:
            base = f"{base} | {' '.join(extras)}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


class StructuredLogger:
    """Thin wrapper over :class:`logging.Logger` accepting keyword fields."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, message: str, *, exc_info: Any = None, **fields: Any) -> None:
        if not self._logger.isEnabledFor(level):
            return
        self._logger.log(level, message, exc_info=exc_info, extra={"structured_fields": fields})

    def debug(self, message: str, **fields: Any) -> None:
        self._log(logging.DEBUG, message, **fields)

    def info(self, message: str, **fields: Any) -> None:
        self._log(logging.INFO, message, **fields)

    def warning(self, message: str, **fields: Any) -> None:
        self._log(logging.WARNING, message, **fields)

    def error(self, message: str, *, exc_info: Any = None, **fields: Any) -> None:
        self._log(logging.ERROR, message, exc_info=exc_info, **fields)


def configure_logging(
    *,
    level: str = "INFO",
    json_output: bool = True,
    redact_pii: bool = True,
    stream: Any = None,
) -> logging.Logger:
    """Configure the root ``hirelens`` logger idempotently."""
    root = logging.getLogger("hirelens")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.propagate = False

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonLogFormatter() if json_output else ConsoleLogFormatter())
    handler.addFilter(ContextFilter())
    if redact_pii:
        handler.addFilter(RedactingFilter())
    root.addHandler(handler)
    return root


def get_logger(name: str) -> StructuredLogger:
    """Return a :class:`StructuredLogger` scoped under the ``hirelens`` namespace."""
    qualified = name if name.startswith("hirelens") else f"hirelens.{name}"
    return StructuredLogger(logging.getLogger(qualified))


@contextmanager
def log_operation(logger: StructuredLogger, operation: str, **fields: Any) -> Iterator[None]:
    """Emit start, completion, or failure logs with elapsed milliseconds."""
    start = time.perf_counter()
    logger.debug(f"Starting {operation}", operation=operation, **fields)
    try:
        yield
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.error(
            f"Failed {operation}",
            exc_info=exc,
            operation=operation,
            duration_ms=elapsed_ms,
            error_type=type(exc).__name__,
            **fields,
        )
        raise
    else:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(f"Completed {operation}", operation=operation, duration_ms=elapsed_ms, **fields)
