"""HireLens: structured resume parsing and explainable candidate matching.

This package provides pure-stdlib primitives for ingesting resumes and job
descriptions, normalizing skills and timelines, and scoring candidate fit
using lexical, taxonomy, and vector matching strategies.
"""

from __future__ import annotations

from dataclasses import dataclass

__title__ = "hirelens"
__version__ = "0.1.0"
__license__ = "MIT"


@dataclass(frozen=True, slots=True)
class PackageInfo:
    """Immutable metadata describing the installed HireLens package."""

    name: str
    version: str
    license: str
    description: str


def get_version() -> str:
    """Return the semantic version string of HireLens."""
    return __version__


def get_package_info() -> PackageInfo:
    """Return structured package metadata for diagnostics and CLI banners."""
    return PackageInfo(
        name=__title__,
        version=__version__,
        license=__license__,
        description="Structured resume parsing and explainable candidate matching.",
    )


__all__ = [
    "PackageInfo",
    "__license__",
    "__title__",
    "__version__",
    "get_package_info",
    "get_version",
]
