"""HireLens HTTP API package with graceful optional dependency guards."""

from __future__ import annotations

try:
    import fastapi  # type: ignore  # noqa: F401

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

try:
    import pydantic  # type: ignore  # noqa: F401

    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False

try:
    import httpx  # type: ignore  # noqa: F401

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

try:
    import uvicorn  # type: ignore  # noqa: F401

    UVICORN_AVAILABLE = True
except ImportError:
    UVICORN_AVAILABLE = False

from .middleware import (
    DEFAULT_SECURITY_HEADERS,
    RateLimitConfig,
    RateLimitResult,
    RequestContext,
    TokenBucketRateLimiter,
    build_security_headers,
    extract_request_id,
    sanitize_path,
)

__all__ = [
    "FASTAPI_AVAILABLE",
    "PYDANTIC_AVAILABLE",
    "HTTPX_AVAILABLE",
    "UVICORN_AVAILABLE",
    "DEFAULT_SECURITY_HEADERS",
    "RateLimitConfig",
    "RateLimitResult",
    "RequestContext",
    "TokenBucketRateLimiter",
    "build_security_headers",
    "extract_request_id",
    "sanitize_path",
]
