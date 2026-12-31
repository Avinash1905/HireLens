"""Smoke tests for package metadata and CLI entrypoint."""

from __future__ import annotations

import json

import hirelens
from hirelens import PackageInfo, get_package_info, get_version
from hirelens.cli import main as cli_main


def test_package_metadata() -> None:
    assert get_version() == hirelens.__version__
    info = get_package_info()
    assert isinstance(info, PackageInfo)
    assert info.name == "hirelens"
    assert info.license == "MIT"


def test_cli_info_outputs_valid_json(capsys: object) -> None:
    exit_code = cli_main(["info"])
    assert exit_code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["name"] == "hirelens"
    assert payload["version"] == get_version()


def test_cli_anonymize_and_lint_commands(capsys: object) -> None:
    rc_anon = cli_main(
        ["anonymize", "--text", "Contact alice@example.com for details", "--name", "Alice"]
    )
    assert rc_anon == 0
    anon_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert "alice@example.com" not in anon_out["anonymized_text"]
    assert anon_out["total_redactions"] >= 1

    rc_lint = cli_main(["lint-jd", "--text", "We want a rockstar digital native", "--title", "SRE"])
    assert rc_lint == 0
    lint_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert lint_out["issue_count"] >= 2
    assert lint_out["inclusivity_score"] < 100.0
