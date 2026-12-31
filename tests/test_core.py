"""Unit tests for core settings and structured exceptions."""

from __future__ import annotations

import pytest

from hirelens.core.config import (
    Environment,
    HireLensSettings,
    MatchingSettings,
    load_settings,
)
from hirelens.core.exceptions import (
    HireLensError,
    NotFoundError,
    RetryExhaustedError,
    ValidationError,
    format_error,
)


def test_load_settings_defaults_and_redaction() -> None:
    settings = load_settings({})
    assert settings.environment is Environment.DEVELOPMENT
    assert not settings.is_production

    with_secret = HireLensSettings(environment=Environment.PRODUCTION, api_key="sk-secret-123")
    assert with_secret.is_production
    assert with_secret.to_dict(redact_secrets=True)["api_key"] == "***"
    assert with_secret.to_dict(redact_secrets=False)["api_key"] == "sk-secret-123"


def test_load_settings_overrides_from_env() -> None:
    env = {
        "HIRELENS_ENV": "staging",
        "HIRELENS_LOG_LEVEL": "debug",
        "HIRELENS_BM25_K1": "1.8",
        "HIRELENS_PARSE_EXTENSIONS": ".txt,.docx",
        "HIRELENS_CACHE_ENABLED": "false",
    }
    settings = load_settings(env)
    assert settings.environment is Environment.STAGING
    assert settings.logging.level == "DEBUG"
    assert settings.matching.bm25_k1 == pytest.approx(1.8)
    assert settings.parsing.allowed_extensions == (".txt", ".docx")
    assert settings.cache.enabled is False


def test_matching_settings_rejects_bad_weight_sum() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        MatchingSettings(skill_weight=0.5, bm25_weight=0.5, vector_weight=0.5)


def test_exception_hierarchy_serialization() -> None:
    err = ValidationError("Invalid score", field="score")
    assert isinstance(err, HireLensError)
    payload = err.to_dict()["error"]
    assert payload["code"] == "VALIDATION_ERROR"
    assert payload["status"] == 422
    assert payload["details"]["field"] == "score"

    nf = NotFoundError("candidate", "c-42")
    assert nf.to_dict()["error"]["status"] == 404

    retrying = RetryExhaustedError("failed", attempts=3, last_error=RuntimeError("boom"))
    assert retrying.retryable is True
    assert retrying.to_dict()["error"]["details"]["attempts"] == 3

    unknown = format_error(RuntimeError("unexpected"))
    assert unknown["error"]["code"] == "INTERNAL_ERROR"
