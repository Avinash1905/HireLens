"""Unit tests for resume skill extraction, sectionizing, and timelines."""

from __future__ import annotations

import pytest

from hirelens.api.routes_candidates import extract_known_skills
from hirelens.matching.hybrid import tokenize


def test_extract_known_skills_from_resume(sample_resume_text: str) -> None:
    skills = extract_known_skills(sample_resume_text)
    assert "python" in skills
    assert "fastapi" in skills
    assert "postgresql" in skills
    assert "docker" in skills
    assert "kubernetes" in skills
    assert skills == sorted(set(skills))


def test_extract_known_skills_case_insensitive_and_word_boundary() -> None:
    skills = extract_known_skills("Experience with SQL, React, and AWS; no hidden keywords.")
    assert skills == ["aws", "react", "sql"]


def test_tokenize_removes_stopwords_and_preserves_tech_tokens() -> None:
    tokens = tokenize("Built APIs in Python with C++ and PostgreSQL for the team")
    assert "python" in tokens
    assert "postgresql" in tokens
    assert "the" not in tokens
    assert "for" not in tokens


def test_optional_sectionizer_module_importable() -> None:
    mod = pytest.importorskip("hirelens.parsing.sectionizer")
    assert mod is not None


def test_optional_timeline_module_importable() -> None:
    mod = pytest.importorskip("hirelens.parsing.timeline")
    assert mod is not None
