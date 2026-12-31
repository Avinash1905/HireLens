"""Typed application settings loaded from environment variables or dicts."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

ENV_PREFIX = "HIRELENS_"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


class Environment(str, Enum):
    """Deployment environment classification."""

    DEVELOPMENT = "development"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid boolean setting value: {raw!r}")


def _parse_int(raw: str | None, default: int, *, name: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Setting {name} must be an integer, got {raw!r}") from exc


def _parse_float(raw: str | None, default: float, *, name: str) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Setting {name} must be a float, got {raw!r}") from exc


def _parse_csv_tuple(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None or raw.strip() == "":
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    """Configuration for structured logging output."""

    level: str = "INFO"
    json_output: bool = True
    redact_pii: bool = True

    def __post_init__(self) -> None:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level.upper() not in valid:
            raise ValueError(f"Unsupported log level {self.level!r}; expected one of {sorted(valid)}")


@dataclass(frozen=True, slots=True)
class ParsingSettings:
    """Configuration for resume and job description ingestion."""

    max_file_bytes: int = 5 * 1024 * 1024
    allowed_extensions: tuple[str, ...] = (".txt", ".md", ".html", ".htm", ".docx")
    default_encoding: str = "utf-8"
    strict_dates: bool = False

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        if not self.allowed_extensions:
            raise ValueError("allowed_extensions must not be empty")


@dataclass(frozen=True, slots=True)
class MatchingSettings:
    """Weights and thresholds for candidate-to-job matching."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    embedding_dim: int = 256
    skill_weight: float = 0.45
    bm25_weight: float = 0.30
    vector_weight: float = 0.25
    min_match_score: float = 0.25

    def __post_init__(self) -> None:
        if self.bm25_k1 <= 0:
            raise ValueError("bm25_k1 must be positive")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError("bm25_b must be between 0.0 and 1.0")
        if self.embedding_dim < 16:
            raise ValueError("embedding_dim must be at least 16")
        if not (0.0 <= self.min_match_score <= 1.0):
            raise ValueError("min_match_score must be between 0.0 and 1.0")
        total = self.skill_weight + self.bm25_weight + self.vector_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Matching weights must sum to 1.0, got {total:.4f}")


@dataclass(frozen=True, slots=True)
class CacheSettings:
    """Configuration for in-memory LRU/TTL caching."""

    enabled: bool = True
    max_entries: int = 1024
    default_ttl_seconds: float = 300.0

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if self.default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")


@dataclass(frozen=True, slots=True)
class TelemetrySettings:
    """Configuration for in-process metrics and tracing."""

    enabled: bool = True
    service_name: str = "hirelens"
    sample_rate: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.sample_rate <= 1.0):
            raise ValueError("sample_rate must be between 0.0 and 1.0")


@dataclass(frozen=True, slots=True)
class HireLensSettings:
    """Top-level configuration container for HireLens."""

    environment: Environment = Environment.DEVELOPMENT
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    api_key: str | None = None
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    parsing: ParsingSettings = field(default_factory=ParsingSettings)
    matching: MatchingSettings = field(default_factory=MatchingSettings)
    cache: CacheSettings = field(default_factory=CacheSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)

    @property
    def is_production(self) -> bool:
        """Return True when running in the production environment."""
        return self.environment is Environment.PRODUCTION

    def to_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        """Serialize settings into a JSON-compatible dictionary."""
        key_value = "***" if (redact_secrets and self.api_key) else self.api_key
        return {
            "environment": self.environment.value,
            "data_dir": str(self.data_dir),
            "api_key": key_value,
            "logging": {
                "level": self.logging.level,
                "json_output": self.logging.json_output,
                "redact_pii": self.logging.redact_pii,
            },
            "parsing": {
                "max_file_bytes": self.parsing.max_file_bytes,
                "allowed_extensions": list(self.parsing.allowed_extensions),
                "default_encoding": self.parsing.default_encoding,
                "strict_dates": self.parsing.strict_dates,
            },
            "matching": {
                "bm25_k1": self.matching.bm25_k1,
                "bm25_b": self.matching.bm25_b,
                "embedding_dim": self.matching.embedding_dim,
                "skill_weight": self.matching.skill_weight,
                "bm25_weight": self.matching.bm25_weight,
                "vector_weight": self.matching.vector_weight,
                "min_match_score": self.matching.min_match_score,
            },
            "cache": {
                "enabled": self.cache.enabled,
                "max_entries": self.cache.max_entries,
                "default_ttl_seconds": self.cache.default_ttl_seconds,
            },
            "telemetry": {
                "enabled": self.telemetry.enabled,
                "service_name": self.telemetry.service_name,
                "sample_rate": self.telemetry.sample_rate,
            },
        }


def load_settings(environ: Mapping[str, str] | None = None, *, prefix: str = ENV_PREFIX) -> HireLensSettings:
    """Build and validate :class:`HireLensSettings` from an environment mapping."""
    env = os.environ if environ is None else environ

    def get(key: str) -> str | None:
        return env.get(f"{prefix}{key}")

    env_name = (get("ENV") or Environment.DEVELOPMENT.value).strip().lower()
    environment = Environment(env_name)

    return HireLensSettings(
        environment=environment,
        data_dir=Path(get("DATA_DIR") or "./data"),
        api_key=get("API_KEY"),
        logging=LoggingSettings(
            level=(get("LOG_LEVEL") or "INFO").upper(),
            json_output=_parse_bool(get("LOG_JSON"), True),
            redact_pii=_parse_bool(get("LOG_REDACT_PII"), True),
        ),
        parsing=ParsingSettings(
            max_file_bytes=_parse_int(get("PARSE_MAX_BYTES"), 5 * 1024 * 1024, name="PARSE_MAX_BYTES"),
            allowed_extensions=_parse_csv_tuple(
                get("PARSE_EXTENSIONS"), (".txt", ".md", ".html", ".htm", ".docx")
            ),
            default_encoding=get("PARSE_ENCODING") or "utf-8",
            strict_dates=_parse_bool(get("PARSE_STRICT_DATES"), False),
        ),
        matching=MatchingSettings(
            bm25_k1=_parse_float(get("BM25_K1"), 1.5, name="BM25_K1"),
            bm25_b=_parse_float(get("BM25_B"), 0.75, name="BM25_B"),
            embedding_dim=_parse_int(get("EMBEDDING_DIM"), 256, name="EMBEDDING_DIM"),
            skill_weight=_parse_float(get("SKILL_WEIGHT"), 0.45, name="SKILL_WEIGHT"),
            bm25_weight=_parse_float(get("BM25_WEIGHT"), 0.30, name="BM25_WEIGHT"),
            vector_weight=_parse_float(get("VECTOR_WEIGHT"), 0.25, name="VECTOR_WEIGHT"),
            min_match_score=_parse_float(get("MIN_MATCH_SCORE"), 0.25, name="MIN_MATCH_SCORE"),
        ),
        cache=CacheSettings(
            enabled=_parse_bool(get("CACHE_ENABLED"), True),
            max_entries=_parse_int(get("CACHE_MAX_ENTRIES"), 1024, name="CACHE_MAX_ENTRIES"),
            default_ttl_seconds=_parse_float(get("CACHE_TTL_SECONDS"), 300.0, name="CACHE_TTL_SECONDS"),
        ),
        telemetry=TelemetrySettings(
            enabled=_parse_bool(get("TELEMETRY_ENABLED"), True),
            service_name=get("SERVICE_NAME") or "hirelens",
            sample_rate=_parse_float(get("TELEMETRY_SAMPLE_RATE"), 1.0, name="TELEMETRY_SAMPLE_RATE"),
        ),
    )
