"""The shareable probe format must have no free-text fields, even on failure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from canitoolcall import cli
from canitoolcall.probe import BUILTIN_SCENARIOS
from canitoolcall.probe_summary import SCENARIO_IDS, summary_report

_COUNTS = {"pass": 1, "fail": 0, "error": 0, "skip": 0}
_ROW = {"scenario_id": "single-call", "api": "chat", "stream": False, "check": "scenario", "status": "pass"}


def test_summary_cli_both_apis(mock_openai: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert set(SCENARIO_IDS) == {s.id for s in BUILTIN_SCENARIOS}
    mock_openai.override("single-call", content="private reply", reasoning="private reasoning", tool_calls=())
    mock_openai.override("parallel-calls", status=500, error_body="private failure")
    args = ["probe", "--base-url", mock_openai.base_url, "--model", "private model", "--api", "both"]
    assert cli.main([*args, "--summary-json", "-"]) == cli.EXIT_FAILURES
    captured = capsys.readouterr()
    assert captured.err.startswith("summary: ")
    assert "private" not in captured.out + captured.err
    assert mock_openai.base_url not in captured.out + captured.err
    data = json.loads(captured.out)
    assert set(data) == {"schema_version", "summary", "outcomes"}
    assert data["schema_version"] == "1.0"
    rows = data["outcomes"]
    assert len(rows) == 6 * len(BUILTIN_SCENARIOS)
    assert all(row.keys() == _ROW.keys() for row in rows)
    assert {row["api"] for row in rows} == {"chat", "responses"}
    assert {row["check"] for row in rows} == {"scenario", "stream_equals_nonstream"}
    assert {row["status"] for row in rows} == set(_COUNTS)
    assert data["summary"] == {status: sum(row["status"] == status for row in rows) for status in _COUNTS}
    assert summary_report(data) == data


def test_summary_cli_file(mock_openai: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "summary.json"
    args = ["probe", "--base-url", mock_openai.base_url, "--model", "private model", "--no-stream"]
    with pytest.raises(SystemExit, match="2"):
        cli.main([*args, "--summary-json", str(out), "--json", "-"])
    assert not mock_openai.requests and not out.exists()
    capsys.readouterr()

    assert cli.main([*args, "--summary-json", str(out)]) == cli.EXIT_OK
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["outcomes"] == [{**_ROW, "scenario_id": s.id} for s in BUILTIN_SCENARIOS]
    assert data["summary"] == {**_COUNTS, "pass": len(BUILTIN_SCENARIOS)}
    assert capsys.readouterr().out == f"summary: {len(BUILTIN_SCENARIOS)} pass, 0 fail, 0 error, 0 skip\n"


def test_summary_cli_write_error(mock_openai: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "private-directory" / "summary.json"
    args = ["probe", "--base-url", mock_openai.base_url, "--model", "private-model", "--no-stream"]
    assert cli.main([*args, "--summary-json", str(out)]) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert "cannot write JSON report" in captured.err
    assert "private" not in captured.err + captured.out
    assert not out.exists()


def test_summary_legacy_chat_only() -> None:
    row = {**_ROW, "observed": {"arguments": "private"}, "warnings": ["private"], "future_field": "private"}
    del row["api"]
    report = {"canitoolcall_version": "0.2.0", "summary": _COUNTS, "outcomes": [row], "model": "private"}
    assert summary_report(report) == {"schema_version": "1.0", "summary": _COUNTS, "outcomes": [_ROW]}


@pytest.mark.parametrize(
    "bad",
    [
        {"schema_version": "2.0"},
        {"summary": None},
        {"summary": {"pass": 1}},
        {"summary": {**_COUNTS, "pass": True}},
        {"summary": {**_COUNTS, "pass": 1.0}},
        {"summary": {**_COUNTS, "pass": 2}},
        {"outcomes": {}},
        {"outcomes": []},
        {"outcomes": [None]},
        {"outcomes": [_ROW, {**_ROW, "status": "fail"}], "summary": {**_COUNTS, "fail": 1}},
        *[{"outcomes": [{k: v for k, v in _ROW.items() if k != missing}]} for missing in _ROW],
        *[{"outcomes": [{**_ROW, k: "private"}]} for k in _ROW],
        {"outcomes": [{**_ROW, "stream": 0}]},
        {"outcomes": [{**_ROW, "status": []}]},
        {"outcomes": [{**_ROW, "check": "stream_equals_nonstream"}]},
    ],
)
def test_summary_rejects_malformed_reports_without_echoing_inputs(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as exc:
        summary_report({"canitoolcall_version": "0.3.0", "summary": _COUNTS, "outcomes": [_ROW], **bad})
    assert "private" not in str(exc.value)
