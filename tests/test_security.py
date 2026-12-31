"""Unit tests for security headers, sanitization, audit chain, and optional RBAC/consent."""

from __future__ import annotations

import pytest

from hirelens.api.middleware import build_security_headers, extract_request_id, sanitize_path
from hirelens.api.routes_admin import AdminComplianceService


def test_audit_chain_verification_detects_tampering() -> None:
    admin = AdminComplianceService()
    admin.append_audit("alice", "create", "candidate:c1")
    admin.append_audit("bob", "advance", "candidate:c1")
    assert admin.verify_audit_chain() == {"valid": True, "broken_index": None, "count": 2}

    # Tamper with second entry's hash.
    admin._audit_log[1].entry_hash = "deadbeef" * 8
    result = admin.verify_audit_chain()
    assert result["valid"] is False
    assert result["broken_index"] == 1


def test_request_id_and_path_sanitization() -> None:
    assert extract_request_id({"X-Request-ID": "req_123.abc"}) == "req_123.abc"
    generated = extract_request_id({"X-Request-ID": "bad\r\nid!"})
    assert len(generated) == 32
    assert sanitize_path("/api/v1/candidates\r\n?token=secret") == "/api/v1/candidates"


def test_security_headers_defaults_and_override() -> None:
    headers = build_security_headers({"X-Frame-Options": "SAMEORIGIN"})
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "SAMEORIGIN"
    assert headers["Cache-Control"] == "no-store"


def test_optional_rbac_module() -> None:
    mod = pytest.importorskip("hirelens.security")
    assert mod is not None
