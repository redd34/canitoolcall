"""Only loopback mocks and dummy credentials."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from canitoolcall import cli
from canitoolcall.probe import BUILTIN_SCENARIOS, probe
from canitoolcall.probe_redaction import redact_report


@pytest.mark.parametrize("destination", ["-", "report.json"])
def test_cli_filters_success_failure_and_error(
    destination: str,
    mock_openai: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = "dummy-key test+/=abc123"
    encoded = base64.urlsafe_b64encode(f"Bearer {key}".encode()).decode().rstrip("=")
    escaped = quote(key, safe="")
    monkeypatch.setenv("CANITOOLCALL_API_KEY", key)
    mock_openai.override("single-call", content=key, reasoning=encoded)
    mock_openai.override("parallel-calls", tool_calls=((escaped, json.dumps({"city": key})),))
    mock_openai.override("empty-args", status=500, error_body=f"Bearer {key} {escaped}")
    path = "-" if destination == "-" else str(tmp_path / destination)
    args = ["probe", "--base-url", mock_openai.base_url, "--model", "m", "--api", "both", "--json", path]
    assert cli.main(args) == 1
    terminal = capsys.readouterr()
    blob = terminal.out if path == "-" else Path(path).read_text(encoding="utf-8")
    for form in (key, encoded, escaped):
        assert form not in terminal.err + terminal.out + blob
    rows = json.loads(blob)["outcomes"]
    successes = [r for r in rows if r["scenario_id"] == "single-call" and r["observed"]]
    assert len(successes) == 4
    for row in successes:
        assert row["status"] == "pass"
        assert row["observed"]["content"] == row["observed"]["reasoning_content"] == "***"
    assert any(row["status"] == "error" and "***" in row["detail"] for row in rows)
    assert "***" in (terminal.err if path == "-" else terminal.out)


def test_short_local_key_does_not_change_judgments(mock_openai: Any) -> None:
    mock_openai.override("single-call", content="pass")
    report = probe(mock_openai.base_url, "m", api_key="pass", scenarios=BUILTIN_SCENARIOS[:1], stream_modes=(False,))
    assert report.summary()["pass"] == 1
    assert report.outcomes[0].observed and report.outcomes[0].observed.content == "***"


def test_redaction_preserves_schema_and_filters_raw_fields_and_cut_warnings() -> None:
    key = "name-0123456789"
    row = {"warnings": ["last " + key[:7]], "observed": {"tool_calls": [{"name": "f", "arguments_raw": {key: key}}]}}
    clean = redact_report({"outcomes": [row]}, key)["outcomes"][0]
    assert clean["warnings"] == ["last ***"]
    assert clean["observed"]["tool_calls"] == [{"name": "f", "arguments_raw": {"***": "***"}}]


def test_mismatch_diagnostic_never_quotes_a_partial_key(mock_openai: Any) -> None:
    key = "dummy-truncated-0123456789"
    mock_openai.override("single-call", done_arguments="x" * 60 + key)
    report = probe(mock_openai.base_url, "m", api_key=key, apis=("responses",), scenarios=BUILTIN_SCENARIOS[:1])
    assert "response.function_call_arguments.done" in report.render_text()
    assert key[:20] not in report.render_text() + json.dumps(report.to_dict())


@pytest.mark.parametrize("user", ["user", "u", "provider-user"])
def test_trimmed_and_encoded_credentials_in_success_and_error(mock_openai: Any, user: str) -> None:
    bare = "dummy-Test+encoded/value=23"
    encoded = quote(bare, safe="").replace("%2B", "%2b").replace("%2F", "%2f").replace("%3D", "%3d")
    basic = base64.b64encode(f"{user}:{bare}".encode()).decode()
    variants = (bare, encoded, basic, basic.rstrip("="))
    echo = " | ".join(variants)
    mock_openai.override("single-call", content=echo)
    mock_openai.override("parallel-calls", status=401, error_body=echo)
    report = probe(
        mock_openai.base_url, "m", api_key=f" {bare} ", scenarios=BUILTIN_SCENARIOS[:2], stream_modes=(False,)
    )
    assert [row.status for row in report.outcomes] == ["pass", "error"]
    assert report.outcomes[0].observed and report.outcomes[0].observed.content == " | ".join(["***"] * 4)
    assert "***" in report.render_text()
    for form in variants:
        assert form not in report.render_text() + json.dumps(report.to_dict())


@pytest.mark.parametrize("key", ["a", "weather", "get"])
def test_short_key_preserves_public_tool_names_but_filters_echoes(mock_openai: Any, key: str) -> None:
    mock_openai.override("single-call", content=f"Bearer {key}")
    report = probe(mock_openai.base_url, "m", api_key=key, scenarios=BUILTIN_SCENARIOS[:1], stream_modes=(False,))
    row = report.outcomes[0]
    assert row.status == "pass" and row.observed and row.observed.content == "***"
    assert row.observed.tool_calls[0].name == "get_weather"
    assert row.detail and "get_weather" in row.detail
    assert redact_report(
        {"outcomes": [{"detail": f"prefix{key}suffix", "observed": {"tool_calls": [{"name": key}]}}]}, key
    )["outcomes"][0] == {"detail": "prefix***suffix", "observed": {"tool_calls": [{"name": "***"}]}}
