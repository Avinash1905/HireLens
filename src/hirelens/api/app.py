"""FastAPI application factory for HireLens with graceful optional imports."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from fastapi import FastAPI, Request  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore

    FASTAPI_AVAILABLE = True
except ImportError:
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    CORSMiddleware = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False

try:
    import uvicorn  # type: ignore

    UVICORN_AVAILABLE = True
except ImportError:
    uvicorn = None  # type: ignore[assignment]
    UVICORN_AVAILABLE = False

from .middleware import (
    RateLimitConfig,
    RequestContextMiddleware,
    TokenBucketRateLimiter,
)

logger = logging.getLogger("hirelens.api.app")

API_VERSION = "0.1.0"


@dataclass
class AppSettings:
    """Runtime settings for the HireLens HTTP API."""

    title: str = "HireLens API"
    version: str = API_VERSION
    debug: bool = False
    cors_origins: List[str] = field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    rate_limit_rpm: float = 120.0
    rate_limit_burst: int = 30
    enable_rate_limit: bool = True

    @classmethod
    def from_env(cls) -> "AppSettings":
        raw_origins = os.getenv(
            "HIRELENS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        )
        origins = [item.strip() for item in raw_origins.split(",") if item.strip()]
        return cls(
            debug=os.getenv("HIRELENS_DEBUG", "false").lower() in {"1", "true", "yes"},
            cors_origins=origins or ["http://localhost:5173"],
            rate_limit_rpm=float(os.getenv("HIRELENS_RATE_LIMIT_RPM", "120")),
            rate_limit_burst=int(os.getenv("HIRELENS_RATE_LIMIT_BURST", "30")),
            enable_rate_limit=os.getenv("HIRELENS_ENABLE_RATE_LIMIT", "true").lower()
            in {"1", "true", "yes"},
        )


def _health_payload(settings: AppSettings) -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "hirelens",
        "version": settings.version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _register_optional_routers(app: Any) -> List[str]:
    """Attach available route modules without hard-failing if a slice is absent."""
    mounted: List[str] = []
    router_specs = [
        ("routes_candidates", "router"),
        ("routes_interviews", "router"),
        ("routes_admin", "router"),
    ]
    for module_name, attr_name in router_specs:
        try:
            module = __import__(f"{__package__}.{module_name}", fromlist=[attr_name])
            router = getattr(module, attr_name, None)
            if router is not None:
                app.include_router(router)
                mounted.append(module_name)
        except ImportError as exc:
            logger.debug("Skipping optional router %s: %s", module_name, exc)
    return mounted


def create_app(settings: Optional[AppSettings] = None) -> Any:
    """Create and configure the HireLens FastAPI application.

    Raises ``ImportError`` with installation instructions if ``fastapi`` is absent.
    """
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "fastapi is required to create the HireLens HTTP app. "
            "Install it with: pip install 'hirelens[api]'"
        )

    cfg = settings or AppSettings.from_env()
    app = FastAPI(
        title=cfg.title,
        version=cfg.version,
        debug=cfg.debug,
        description=(
            "Explainable, fairness-audited recruiting intelligence API for resume "
            "parsing, candidate matching, structured interviews, and compliance."
        ),
    )

    rate_limiter = TokenBucketRateLimiter(
        RateLimitConfig(
            requests_per_minute=cfg.rate_limit_rpm,
            burst=cfg.rate_limit_burst,
            enabled=cfg.enable_rate_limit,
        )
    )
    app.state.settings = cfg
    app.state.rate_limiter = rate_limiter

    if CORSMiddleware is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    app.add_middleware(RequestContextMiddleware, rate_limiter=rate_limiter)

    @app.get("/health", tags=["system"])
    async def health() -> Dict[str, Any]:
        return _health_payload(cfg)

    @app.get("/ready", tags=["system"])
    async def ready() -> Dict[str, Any]:
        return {
            "status": "ready",
            "version": cfg.version,
            "routers": list(app.state.mounted_routers),
        }

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> Any:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=400,
            content={
                "error": "validation_error",
                "detail": str(exc),
                "request_id": request_id,
            },
        )

    @app.exception_handler(KeyError)
    async def handle_key_error(request: Request, exc: KeyError) -> Any:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=404,
            content={
                "error": "not_found",
                "detail": str(exc),
                "request_id": request_id,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> Any:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled API error (request_id=%s)", request_id)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected error occurred.",
                "request_id": request_id,
            },
        )

    app.state.mounted_routers = _register_optional_routers(app)
    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
) -> None:
    """Start the HireLens API using uvicorn when installed."""
    if not UVICORN_AVAILABLE:
        raise ImportError(
            "uvicorn is required to serve the HireLens API. "
            "Install it with: pip install 'hirelens[api]'"
        )
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "fastapi is required to serve the HireLens API. "
            "Install it with: pip install 'hirelens[api]'"
        )
    uvicorn.run(
        "hirelens.api.app:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
    )
