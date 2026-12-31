"""Shared pytest fixtures for the HireLens test suite."""

from __future__ import annotations

import pytest


@pytest.fixture
def sample_resume_text() -> str:
    return (
        "Jordan Rivera\n"
        "Email: jordan.rivera@example.com | Phone: (555) 234-5678\n"
        "GitHub: https://github.com/jordanrivera\n"
        "B.S. Computer Science, 2019\n"
        "Senior Backend Engineer with 6 years building Python, FastAPI, PostgreSQL, "
        "Docker, and Kubernetes services. He led API reliability improvements.\n"
    )


@pytest.fixture
def sample_job_description() -> str:
    return (
        "We are seeking a Senior Backend Engineer experienced in Python, FastAPI, "
        "PostgreSQL, Docker, and Kubernetes to build reliable recruiting APIs."
    )
