"""HTTP middleware helpers and optional FastAPI/ASGI wrappers for HireLens."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, MutableMapping, Optional

try:
    from starlette.middleware.base import BaseHTTPMiddleware  # type: ignore
    from starlette.responses import JSONResponse  # type: ignore

    STARLETTE_AVAILABLE = True
except ImportError:
    BaseHTTPMiddleware = object  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment]
    STARLETTE_AVAILABLE = False

logger = logging.getLogger("hirelens.api.middleware")

REQUEST_ID_HEADER = "X-Request-ID"
RESPONSE_TIME_HEADER = "X-Process-Time-Ms"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

DEFAULT_SECURITY_HEADERS: Dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


@dataclass(frozen=True)
class RateLimitConfig:
    """Configuration for per-key token bucket rate limiting."""

    requests_per_minute: float = 120.0
    burst: int = 30
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if self.burst < 1:
            raise ValueError("burst must be at least 1")


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a single rate-limit check."""

    allowed: bool
    remaining: int
    limit: int
    retry_after_seconds: float = 0.0

    def to_headers(self) -> Dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
        }
        if not self.allowed:
            headers["Retry-After"] = f"{max(0.1, self.retry_after_seconds):.2f}"
        return headers


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketRateLimiter:
    """Thread-safe in-memory token bucket rate limiter keyed by client identity."""

    def __init__(
        self,
        config: Optional[RateLimitConfig] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or RateLimitConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: Dict[str, _Bucket] = {}

    @property
    def _refill_rate(self) -> float:
        return self.config.requests_per_minute / 60.0

    def check(self, key: str, cost: float = 1.0) -> RateLimitResult:
        """Consume ``cost`` tokens for ``key`` and return the decision."""
        if not self.config.enabled:
            return RateLimitResult(
                allowed=True,
                remaining=self.config.burst,
                limit=self.config.burst,
                retry_after_seconds=0.0,
            )

        now = self._clock()
        normalized_key = (key or "anonymous").strip()[:128] or "anonymous"

        with self._lock:
            bucket = self._buckets.get(normalized_key)
            if bucket is None:
                bucket = _Bucket(tokens=float(self.config.burst), updated_at=now)
                self._buckets[normalized_key] = bucket
            else:
                elapsed = max(0.0, now - bucket.updated_at)
                bucket.tokens = min(
                    float(self.config.burst),
                    bucket.tokens + elapsed * self._refill_rate,
                )
                bucket.updated_at = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return RateLimitResult(
                    allowed=True,
                    remaining=int(bucket.tokens),
                    limit=self.config.burst,
                    retry_after_seconds=0.0,
                )

            deficit = cost - bucket.tokens
            retry_after = deficit / self._refill_rate if self._refill_rate > 0 else 60.0
            return RateLimitResult(
                allowed=False,
                remaining=0,
                limit=self.config.burst,
                retry_after_seconds=round(retry_after, 3),
            )

    def reset(self, key: Optional[str] = None) -> None:
        """Clear one bucket or all buckets."""
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


@dataclass
class RequestContext:
    """Correlation metadata attached to each inbound API request."""

    request_id: str
    method: str
    path: str
    client_ip: str = "unknown"
    started_at: float = field(default_factory=time.perf_counter)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000.0, 2)

    def to_log_dict(self, status_code: int) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "method": self.method,
            "path": sanitize_path(self.path),
            "client_ip": self.client_ip,
            "status_code": status_code,
            "duration_ms": self.elapsed_ms(),
        }


def extract_request_id(headers: Mapping[str, str]) -> str:
    """Return a validated inbound request ID or generate a new UUID4 string."""
    for name, value in headers.items():
        if name.lower() == REQUEST_ID_HEADER.lower():
            candidate = value.strip()
            if SAFE_ID_RE.match(candidate):
                return candidate
    return uuid.uuid4().hex


def sanitize_path(path: str) -> str:
    """Strip control characters and query secrets before logging a request path."""
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]", "", path or "/")
    return cleaned.split("?", 1)[0][:256]


def build_security_headers(
    extra: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return a copy of default security headers merged with optional overrides."""
    merged = dict(DEFAULT_SECURITY_HEADERS)
    if extra:
        merged.update(extra)
    return merged


def apply_response_headers(
    target: MutableMapping[str, str],
    context: RequestContext,
    rate_limit: Optional[RateLimitResult] = None,
) -> None:
    """Populate correlation, timing, security, and rate-limit headers."""
    target[REQUEST_ID_HEADER] = context.request_id
    target[RESPONSE_TIME_HEADER] = f"{context.elapsed_ms():.2f}"
    for key, value in DEFAULT_SECURITY_HEADERS.items():
        target.setdefault(key, value)
    if rate_limit is not None:
        for key, value in rate_limit.to_headers().items():
            target[key] = value


if STARLETTE_AVAILABLE:

    class RequestContextMiddleware(BaseHTTPMiddleware):
        """ASGI middleware adding request IDs, timing, logging, and rate limiting."""

        def __init__(
            self,
            app: Any,
            rate_limiter: Optional[TokenBucketRateLimiter] = None,
            exempt_paths: Optional[set[str]] = None,
        ) -> None:
            super().__init__(app)
            self.rate_limiter = rate_limiter or TokenBucketRateLimiter()
            self.exempt_paths = exempt_paths or {"/health", "/ready", "/metrics"}

        async def dispatch(self, request: Any, call_next: Callable[..., Any]) -> Any:
            req_id = extract_request_id(request.headers)
            client_ip = request.client.host if request.client else "unknown"
            ctx = RequestContext(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                client_ip=client_ip,
            )
            request.state.request_id = req_id
            request.state.request_context = ctx

            rate_result: Optional[RateLimitResult] = None
            if ctx.path not in self.exempt_paths:
                rate_result = self.rate_limiter.check(client_ip)
                if not rate_result.allowed:
                    headers = dict(rate_result.to_headers())
                    headers[REQUEST_ID_HEADER] = req_id
                    logger.warning(
                        "rate_limited",
                        extra=ctx.to_log_dict(status_code=429),
                    )
                    return JSONResponse(
                        status_code=429,
                        content={
                            "error": "rate_limit_exceeded",
                            "detail": "Too many requests; retry shortly.",
                            "request_id": req_id,
                        },
                        headers=headers,
                    )

            response = await call_next(request)
            apply_response_headers(response.headers, ctx, rate_result)
            logger.info(
                "http_request",
                extra=ctx.to_log_dict(status_code=response.status_code),
            )
            return response

else:

    class RequestContextMiddleware:  # type: ignore[no-redef]
        """Fallback placeholder when Starlette/FastAPI is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "FastAPI/Starlette is required to mount RequestContextMiddleware."
            )
