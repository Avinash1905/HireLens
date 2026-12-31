"""Command-line interface for HireLens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from hirelens import get_package_info, get_version
from hirelens.api.app import run_server
from hirelens.api.routes_admin import AdminComplianceService
from hirelens.api.schemas import JdLintRequest
from hirelens.fairness.anonymizer import ResumeAnonymizer


def _read_text_input(text: Optional[str], file_path: Optional[str]) -> str:
    if text is not None:
        return text
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    return sys.stdin.read()


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level HireLens CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="hirelens",
        description="Explainable, fairness-audited recruiting intelligence CLI.",
    )
    parser.add_argument("--version", action="version", version=f"hirelens {get_version()}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Print package metadata as JSON.")

    serve_cmd = subparsers.add_parser("serve", help="Run the FastAPI HTTP server.")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--reload", action="store_true")

    anon_cmd = subparsers.add_parser("anonymize", help="Redact PII from resume text.")
    anon_cmd.add_argument("--text", default=None)
    anon_cmd.add_argument("--file", dest="file_path", default=None)
    anon_cmd.add_argument("--name", action="append", default=[], dest="names")

    lint_cmd = subparsers.add_parser("lint-jd", help="Lint a job description for biased language.")
    lint_cmd.add_argument("--text", default=None)
    lint_cmd.add_argument("--file", dest="file_path", default=None)
    lint_cmd.add_argument("--title", default="")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        info = get_package_info()
        print(
            json.dumps(
                {
                    "name": info.name,
                    "version": info.version,
                    "license": info.license,
                    "description": info.description,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "serve":
        run_server(host=args.host, port=args.port, reload=args.reload)
        return 0

    if args.command == "anonymize":
        raw = _read_text_input(args.text, args.file_path)
        result = ResumeAnonymizer().anonymize(raw, candidate_names=args.names or None)
        print(
            json.dumps(
                {
                    "anonymized_text": result.anonymized_text,
                    "total_redactions": result.total_redactions,
                    "counts_by_category": result.counts_by_category(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "lint-jd":
        raw = _read_text_input(args.text, args.file_path)
        report = AdminComplianceService().lint_job_description(
            JdLintRequest(text=raw, role_title=args.title)
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
