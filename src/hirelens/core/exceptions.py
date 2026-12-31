"""Structured exception hierarchy for all HireLens subsystems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ErrorPayload:
    """Serializable error representation suitable for logs and API responses."""

    code: str
    message: str
    retryable: bool
    http_status: int
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert the payload into a plain dictionary."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "retryable": self.retryable,
                "status": self.http_status,
                "details": dict(self.details),
            }
        }


class HireLensError(Exception):
    """Base exception for all expected domain and infrastructure errors."""

    default_code: str = "HIRELENS_ERROR"
    default_http_status: int = 500
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.details: dict[str, Any] = dict(details) if details else {}
        self.http_status = self.default_http_status if http_status is None else http_status
        self.retryable = self.__class__.retryable if retryable is None else retryable
        if cause is not None:
            self.__cause__ = cause

    def to_payload(self) -> ErrorPayload:
        """Build a structured :class:`ErrorPayload` for this exception."""
        return ErrorPayload(
            code=self.code,
            message=self.message,
            retryable=self.retryable,
            http_status=self.http_status,
            details=dict(self.details),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this exception as a JSON-ready dictionary."""
        return self.to_payload().to_dict()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class ConfigurationError(HireLensError):
    """Raised when configuration loading or validation fails."""

    default_code = "CONFIGURATION_ERROR"
    default_http_status = 500


class ValidationError(HireLensError):
    """Raised when caller input fails schema or business-rule validation."""

    default_code = "VALIDATION_ERROR"
    default_http_status = 422

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        details: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        merged = dict(details) if details else {}
        if field is not None:
            merged["field"] = field
        super().__init__(message, details=merged, **kwargs)
        self.field = field


class NotFoundError(HireLensError):
    """Raised when a requested resource does not exist."""

    default_code = "NOT_FOUND"
    default_http_status = 404

    def __init__(self, resource: str, identifier: str, **kwargs: Any) -> None:
        details = {"resource": resource, "id": identifier, **kwargs.pop("details", {})}
        super().__init__(f"{resource} {identifier!r} not found", details=details, **kwargs)
        self.resource = resource
        self.identifier = identifier


class ConflictError(HireLensError):
    """Raised when an operation conflicts with existing state."""

    default_code = "CONFLICT"
    default_http_status = 409


class ParsingError(HireLensError):
    """Raised when a resume or job description cannot be parsed."""

    default_code = "PARSING_ERROR"
    default_http_status = 422


class UnsupportedFormatError(ParsingError):
    """Raised when attempting to load an unsupported document format."""

    default_code = "UNSUPPORTED_FORMAT"
    default_http_status = 415


class DocumentTooLargeError(ParsingError):
    """Raised when an uploaded document exceeds the configured size limit."""

    default_code = "DOCUMENT_TOO_LARGE"
    default_http_status = 413


class MatchingError(HireLensError):
    """Raised when candidate-to-job matching fails."""

    default_code = "MATCHING_ERROR"
    default_http_status = 500


class EmbeddingError(MatchingError):
    """Raised when text embedding generation or vector validation fails."""

    default_code = "EMBEDDING_ERROR"


class CacheError(HireLensError):
    """Raised when a cache backend encounters an unrecoverable failure."""

    default_code = "CACHE_ERROR"
    retryable = True


class RegistryError(HireLensError):
    """Base error for plugin registry and dependency injection failures."""

    default_code = "REGISTRY_ERROR"


class PluginAlreadyRegisteredError(RegistryError):
    """Raised when registering a duplicate plugin name."""

    default_code = "PLUGIN_ALREADY_REGISTERED"
    default_http_status = 409


class PluginNotFoundError(RegistryError):
    """Raised when looking up an unregistered plugin name."""

    default_code = "PLUGIN_NOT_FOUND"
    default_http_status = 404


class DependencyResolutionError(RegistryError):
    """Raised when the DI container cannot resolve a dependency graph."""

    default_code = "DEPENDENCY_RESOLUTION_ERROR"


class ResilienceError(HireLensError):
    """Base error raised by retry, rate-limit, and circuit-breaker primitives."""

    default_code = "RESILIENCE_ERROR"
    default_http_status = 503
    retryable = True


class CircuitOpenError(ResilienceError):
    """Raised when a call is rejected because a circuit breaker is open."""

    default_code = "CIRCUIT_OPEN"


class RetryExhaustedError(ResilienceError):
    """Raised when all retry attempts have failed."""

    default_code = "RETRY_EXHAUSTED"

    def __init__(self, message: str, *, attempts: int, last_error: BaseException, **kwargs: Any) -> None:
        details = {"attempts": attempts, "last_error": repr(last_error), **kwargs.pop("details", {})}
        super().__init__(message, details=details, cause=last_error, **kwargs)
        self.attempts = attempts
        self.last_error = last_error


class RateLimitExceededError(ResilienceError):
    """Raised when a caller exceeds the configured token-bucket rate limit."""

    default_code = "RATE_LIMIT_EXCEEDED"
    default_http_status = 429


def format_error(exc: BaseException) -> dict[str, Any]:
    """Return a consistent dictionary payload for any exception."""
    if isinstance(exc, HireLensError):
        return exc.to_dict()
    return ErrorPayload(
        code="INTERNAL_ERROR",
        message=str(exc) or type(exc).__name__,
        retryable=False,
        http_status=500,
        details={"exception_type": type(exc).__name__},
    ).to_dict()
