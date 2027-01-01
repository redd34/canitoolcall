"""The GitHub Action (action.yml): its summary renderer, the standalone mock server and the metadata.

Every endpoint here is the local mock server from conftest.py; no real endpoint or key is used.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from canitoolcall import __version__, cli

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / "action.yml"
SUMMARY_SCRIPT = ROOT / "scripts" / "probe_summary.py"
MOCK_SCRIPT = ROOT / "scripts" / "probe_mock_server.py"


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = _load(SUMMARY_SCRIPT)


def _outcome(sid: str, mode: str, status: str, detail: str | None = None, warnings: tuple[str, ...] = ()) -> Any:
    return {
        "scenario_id": sid,
        "check": "stream_equals_nonstream" if mode == "equiv" else "scenario",
        "stream": mode != "nonstream",
        "status": status,
        "detail": detail,
        "warnings": list(warnings),
        "latency_s": 0.0,
        "observed": None,
    }


# Hand-written report data in the shape `canitoolcall probe --json` writes; not from a real endpoint.
SMALL_REPORT: dict[str, Any] = {
    "canitoolcall_version": "0.2.0",
    "base_url": "http://127.0.0.1:8011/v1",
    "model": "mock-model",
    "started_at": "2026-11-19T00:00:00+00:00",
    "finished_at": "2026-11-19T00:00:01+00:00",
    "summary": {"pass": 4, "fail": 1, "error": 0, "skip": 0},
    "outcomes": [
        _outcome("single-call", "nonstream", "pass"),
        _outcome("single-call", "stream", "pass", warnings=("finish_reason was 'stop' after a tool call",)),
        _outcome("single-call", "equiv", "pass"),
        _outcome("parallel-calls", "nonstream", "pass"),
        _outcome("parallel-calls", "stream", "fail", "tool-call delta without an integer 'index'"),
    ],
}

SMALL_MARKDOWN = """\
### CanIToolCall probe: 4 pass, 1 fail, 0 error, 0 skip

| scenario | non-stream | stream | structural match |
|---|---|---|---|
| single-call | pass | pass | pass |
| parallel-calls | pass | **fail** | - |
"""


def test_render_small_report_exactly() -> None:
    assert summary.render(SMALL_REPORT) == SMALL_MARKDOWN


def test_render_both_apis_keeps_each_verdict_without_details() -> None:
    report = {
        **SMALL_REPORT,
        "summary": {"pass": 3, "fail": 1, "error": 0, "skip": 0},
        "outcomes": [
            {**_outcome("parallel-calls", "stream", "fail", "wrong cities"), "api": "chat"},
            {**_outcome("parallel-calls", "equiv", "pass"), "api": "chat"},
            {**_outcome("parallel-calls", "stream", "pass", warnings=("missing id",)), "api": "responses"},
            {**_outcome("parallel-calls", "equiv", "pass"), "api": "responses"},
        ],
    }
    md = summary.render(report)
    assert "| api | scenario | non-stream | stream | structural match |\n|---|---|---|---|---|" in md
    assert "| chat | parallel-calls | - | **fail** | pass |" in md
    assert "| responses | parallel-calls | - | pass | pass |" in md
    assert "wrong cities" not in md and "missing id" not in md


def test_render_all_pass_has_no_problem_sections() -> None:
    report = {
        **SMALL_REPORT,
        "summary": {"pass": 1, "fail": 0, "error": 0, "skip": 0},
        "outcomes": [_outcome("no-call", "nonstream", "pass")],
    }
    md = summary.render(report)
    assert "| no-call | pass | - | - |" in md
    assert "Problems" not in md and "Warnings" not in md


def test_render_omits_free_text_even_for_detailed_reports() -> None:
    evil = "a|b\n<script>alert(1)</script> [x](http://e) `code` *em*"
    report = {
        **SMALL_REPORT,
        "model": evil,
        "base_url": evil,
        "canitoolcall_version": evil,
        "outcomes": [
            {**o, "api": "chat", "detail": evil, "warnings": [evil], "observed": {"content": evil}}
            for o in SMALL_REPORT["outcomes"]
        ],
    }
    assert summary.render(report) == SMALL_MARKDOWN


def test_render_header_shows_the_exit_code() -> None:
    head = summary.render(SMALL_REPORT, exit_code="1").splitlines()[0]
    assert head == "### CanIToolCall probe: 4 pass, 1 fail, 0 error, 0 skip (exit code 1)"


def test_main_revalidates_file_before_rendering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "r.json"
    report = {**SMALL_REPORT, "outcomes": [{**o, "scenario_id": "untrusted"} for o in SMALL_REPORT["outcomes"]]}
    path.write_text(json.dumps(report), encoding="utf-8")
    assert summary.main([str(path), "--exit-code", "1"]) == 0
    output = capsys.readouterr()
    assert "no report" in output.out
    assert "untrusted" not in output.out + output.err


def test_main_writes_markdown_for_a_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps(SMALL_REPORT), encoding="utf-8")
    assert summary.main([str(path), "--exit-code", "1"]) == 0
    assert capsys.readouterr().out == SMALL_MARKDOWN.replace(" 0 skip\n", " 0 skip (exit code 1)\n", 1)


def test_main_without_a_report_says_why(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert summary.main([str(tmp_path / "missing.json"), "--exit-code", "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("### CanIToolCall probe: no report\n")
    assert "exited with code 2" in out


def test_render_real_probe_report(mock_openai: Any, tmp_path: Path) -> None:
    from canitoolcall.probe import BUILTIN_SCENARIOS

    mock_openai.override("parallel-calls", stream=True, omit_index=True)
    out = tmp_path / "report.json"
    code = cli.main(["probe", "--base-url", mock_openai.base_url, "--model", "mock-model", "--json", str(out)])
    assert code == 1
    md = summary.render(json.loads(out.read_text(encoding="utf-8")))
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and not ln.startswith("| scenario")]
    assert [r.split(" | ")[0][2:] for r in rows] == [sc.id for sc in BUILTIN_SCENARIOS]
    assert "| parallel-calls | pass | **fail** | pass |" in rows
    assert md.startswith(f"### CanIToolCall probe: {3 * len(BUILTIN_SCENARIOS) - 1} pass, 1 fail")


# --------------------------------------------------------------------------- standalone mock server


@contextmanager
def mock_server(*args: str, env: dict[str, str] | None = None) -> Iterator[str]:
    proc = subprocess.Popen(
        [sys.executable, str(MOCK_SCRIPT), "--port", "0", *args],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        match = re.fullmatch(r"mock OpenAI-compatible server listening on (http://127\.0\.0\.1:\d+/v1)", line)
        assert match, line
        yield match.group(1)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_mock_server_entrypoint_passes_a_probe(tmp_path: Path) -> None:
    with mock_server() as url:
        assert cli.main(["probe", "--base-url", url, "--model", "mock-model", "--json", str(tmp_path / "r.json")]) == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["summary"]["fail"] == report["summary"]["error"] == 0


def test_mock_server_entrypoint_can_break_one_scenario() -> None:
    with mock_server("--omit-index", "parallel-calls") as url:
        assert cli.main(["probe", "--base-url", url, "--model", "mock-model"]) == 1


def test_mock_server_entrypoint_checks_the_bearer_key(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "selftest-not-a-secret"
    with mock_server("--require-key-env", "MOCK_EXPECTED_KEY", env={"MOCK_EXPECTED_KEY": key}) as url:
        monkeypatch.delenv("SELFTEST_KEY", raising=False)
        assert cli.main(["probe", "--base-url", url, "--model", "m", "--api-key-env", "SELFTEST_KEY"]) == 1
        monkeypatch.setenv("SELFTEST_KEY", key)
        assert cli.main(["probe", "--base-url", url, "--model", "m", "--api-key-env", "SELFTEST_KEY"]) == 0


# --------------------------------------------------------------------------- action.yml


def _action() -> str:
    return ACTION.read_text(encoding="utf-8")


def test_action_default_version_is_the_package_version() -> None:
    # Bump action.yml together with __version__ so `@v<x>` installs the matching release.
    m = re.search(r"\n  version:\n(?:    .*\n)*?    default: \"([^\"]+)\"\n", _action())
    assert m, "inputs.version with a quoted default"
    assert m.group(1) == __version__


def test_action_pins_every_action_to_a_commit_sha() -> None:
    uses = re.findall(r"^ *(?:- )?uses: (\S+)", _action(), re.MULTILINE)
    assert uses
    for ref in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref


def test_action_run_blocks_never_interpolate_expressions() -> None:
    # Inputs reach the shell only through env:, so a crafted input cannot inject commands
    # and no value is pasted into the script text the runner logs.
    text = _action()
    blocks = re.findall(r"\n( +)run: \|\n((?:\1  .*\n|\n)+)", text)
    assert blocks
    for _, body in blocks:
        assert "${{" not in body, body


# --------------------------------------------------------------------------- action.yml run blocks
#
# The probe and summary steps run here as the runner runs them (`bash --noprofile --norc -eo pipefail`),
# with stand-ins for `uvx` and `uv` that run this checkout's canitoolcall and summary script.


def _run_blocks() -> dict[str, str]:
    blocks = [textwrap.dedent(b) for _, b in re.findall(r"\n( +)run: \|\n((?:\1  .*\n|\n)+)", _action())]
    probe = [b for b in blocks if "uvx " in b]
    summ = [b for b in blocks if "probe_summary.py" in b]
    final = [b for b in blocks if 'exit "$CTC_RC"' in b]
    assert len(probe) == len(summ) == len(final) == 1
    return {"probe": probe[0], "summary": summ[0], "final": final[0]}


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_action(
    tmp_path: Path,
    base_url: str,
    *,
    api_key_env: str = "",
    stale: bool = False,
    key: str = "",
    report_path: str = "canitoolcall-probe.json",
    uvx_script: str = "",
    uv_setup_failure: bool = False,
    args: str = "",
) -> dict[str, Any]:
    """Run the probe and summary steps in ``tmp_path``; return their outputs and the summary."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # uvx --from SPEC canitoolcall ARGS...  ->  python -m canitoolcall ARGS...
    (bin_dir / "uvx").write_text(f'#!/bin/sh\nshift 3\nexec "{sys.executable}" -m canitoolcall "$@"\n')
    if uvx_script:
        (bin_dir / "uvx").write_text("#!/bin/sh\n" + uvx_script)
    # uv run --no-project --python SPEC SCRIPT ARGS...  ->  python SCRIPT ARGS...
    fail = 'case "$1" in *probe_redaction.py) echo "uv failed" >&2; exit 1;; esac' if uv_setup_failure else ""
    (bin_dir / "uv").write_text(f'#!/bin/sh\nshift 4\n{fail}\nexec "{sys.executable}" "$@"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    report = work / report_path
    if stale:  # left by an earlier step or run
        report.write_text(json.dumps(SMALL_REPORT), encoding="utf-8")
    output, step_summary = tmp_path / "output", tmp_path / "summary.md"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(step_summary),
        "GITHUB_ACTION_PATH": str(ROOT),
        "CTC_BASE_URL": base_url,
        "CTC_MODEL": "mock-model",
        "CTC_KEY_ENV": api_key_env,
        "CTC_ARGS": args,
        "ALTERNATE_KEY": "another-dummy-value",
        "CTC_VERSION": __version__,
        "CTC_PACKAGE": "",
        "CTC_REPORT": report_path,
    }
    if key:
        env[api_key_env or "CANITOOLCALL_API_KEY"] = key
    blocks = _run_blocks()

    def step(body: str, extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
        cmd = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", body]
        return subprocess.run(cmd, cwd=work, env={**env, **extra}, capture_output=True, text=True, timeout=120)

    probe = step(blocks["probe"], {})
    assert probe.returncode == 0, probe.stderr  # the step itself passes; a later step fails the job
    outputs = dict(ln.split("=", 1) for ln in output.read_text().splitlines())
    summ = step(blocks["summary"], {"CTC_REPORT": outputs.get("report", ""), "CTC_RC": outputs["exit-code"]})
    assert summ.returncode == 0, summ.stderr
    final = step(blocks["final"], {"CTC_RC": outputs["exit-code"]})
    assert final.returncode == int(outputs["exit-code"])
    if outputs["exit-code"] == "2":
        assert not outputs.get("report")
    else:
        assert outputs["report"] == report_path
    return {
        "outputs": outputs,
        "log": probe.stdout + probe.stderr + summ.stdout + summ.stderr + final.stdout + final.stderr,
        "summary": step_summary.read_text(encoding="utf-8"),
        "report": report,
    }


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@needs_bash
def test_action_steps_pass_on_a_conforming_server(mock_openai: Any, tmp_path: Path) -> None:
    r = _run_action(tmp_path, mock_openai.base_url, stale=True)
    assert r["outputs"]["exit-code"] == "0"
    _assert_summary_only(r)
    assert mock_openai.base_url not in r["summary"] + r["log"]
    head = r["summary"].splitlines()[0]
    assert re.fullmatch(r"### CanIToolCall probe: \d+ pass, 0 fail, 0 error, 0 skip \(exit code 0\)", head), head


@needs_bash
def test_action_loopback_pilot(mock_openai: Any, tmp_path: Path) -> None:
    """Only the streamed parallel call should change when its missing index is restored."""
    outcomes = []
    for phase, omit, code in (("before", True, "1"), ("after", False, "0")):
        mock_openai.override("parallel-calls", stream=True, omit_index=omit)
        work = tmp_path / phase
        work.mkdir()
        result = _run_action(work, mock_openai.base_url, args="--api chat")
        assert result["outputs"]["exit-code"] == code
        _assert_summary_only(result)
        report = json.loads(result["report"].read_text(encoding="utf-8"))
        outcomes.append(
            {(row["scenario_id"], row["stream"], row["check"]): row["status"] for row in report["outcomes"]}
        )
    before, after = outcomes
    assert before.keys() == after.keys()
    assert all(status == "pass" for status in after.values())
    assert {k: status for k, status in before.items() if status != after[k]} == {
        ("parallel-calls", True, "scenario"): "fail"
    }


@needs_bash
def test_action_steps_do_not_show_a_stale_report_when_unreachable(tmp_path: Path) -> None:
    r = _run_action(tmp_path, f"http://127.0.0.1:{_closed_port()}/v1", stale=True)
    assert r["outputs"]["exit-code"] == "2"
    assert "cannot reach" in r["log"]
    assert json.loads(r["report"].read_text(encoding="utf-8")) == SMALL_REPORT
    assert r["summary"].startswith("### CanIToolCall probe: no report\n")
    assert "exited with code 2" in r["summary"]


@needs_bash
def test_action_steps_do_not_show_a_stale_report_for_a_bad_key_name(tmp_path: Path) -> None:
    pasted = "sk-pasted-not-a-real-key"
    r = _run_action(tmp_path, "http://127.0.0.1:1/v1", api_key_env=pasted, stale=True)
    assert r["outputs"]["exit-code"] == "2"
    assert "api-key-env must be the NAME" in r["log"]
    assert pasted not in r["log"] and pasted not in r["summary"]
    assert json.loads(r["report"].read_text(encoding="utf-8")) == SMALL_REPORT
    assert r["summary"].startswith("### CanIToolCall probe: no report\n")


def _assert_summary_only(result: dict[str, Any]) -> None:
    report = json.loads(result["report"].read_text(encoding="utf-8"))
    assert set(report) == {"schema_version", "summary", "outcomes"}
    assert report["schema_version"] == "1.0"
    assert set(report["summary"]) == {"pass", "fail", "error", "skip"}
    assert report["outcomes"]
    for row in report["outcomes"]:
        assert set(row) == {"scenario_id", "api", "stream", "check", "status"}
    assert summary.render(report, result["outputs"]["exit-code"]) == result["summary"]


@needs_bash
@pytest.mark.parametrize("key", ["", "dummy-key+/=1234"])
def test_action_filters_before_logging_and_upload(mock_openai: Any, tmp_path: Path, key: str) -> None:
    tool = f"private-tool-{key}"
    mock_openai.override("single-call", tool_calls=((tool, "{}"),))
    result = _run_action(tmp_path, mock_openai.base_url, key=key)
    assert result["outputs"]["exit-code"] == "1"
    _assert_summary_only(result)
    assert "| single-call | **fail**" in result["summary"]
    evidence = result["report"].read_text(encoding="utf-8") + result["log"] + result["summary"]
    for value in ["mock-model", mock_openai.base_url, "private-tool", "Problems"]:
        assert value not in evidence
    if key:
        assert key not in evidence


@needs_bash
@pytest.mark.parametrize(
    "args", ["--api-key-env ALTERNATE_KEY", "--api-key-env=ALTERNATE_KEY", "--api-k ALTERNATE_KEY"]
)
def test_action_rejects_conflicting_key_selection_before_sending(mock_openai: Any, tmp_path: Path, args: str) -> None:
    result = _run_action(tmp_path, mock_openai.base_url, key="default-dummy-value", args=args)
    assert result["outputs"]["exit-code"] == "2"
    assert not mock_openai.requests and not result["report"].exists()
    assert "api-key-env input" in result["log"]
    assert "dummy-value" not in result["log"] + result["summary"]


@needs_bash
def test_keyed_unreachable_endpoint_keeps_reason(tmp_path: Path) -> None:
    key = "not-a-real-secret"
    result = _run_action(tmp_path, f"http://127.0.0.1:{_closed_port()}/v1", key=key)
    assert result["outputs"]["exit-code"] == "2"
    assert "cannot reach" in result["log"]
    assert "no report" in result["summary"] and not result["report"].exists()
    assert key not in result["log"] + result["summary"]


@needs_bash
def test_keyed_usage_error_filters_encoded_key(tmp_path: Path) -> None:
    from urllib.parse import quote

    key = "dummy+secret/key=123"
    encoded = quote(key, safe="")
    result = _run_action(
        tmp_path, "http://127.0.0.1:1/v1", api_key_env="TEST_KEY", key=key, args=f"--timeout {encoded}"
    )
    assert result["outputs"]["exit-code"] == "2"
    assert "--timeout" in result["log"] and "***" in result["log"]
    assert not result["report"].exists()
    for value in (key, encoded):
        assert value not in result["log"] + result["summary"]


@needs_bash
@pytest.mark.parametrize("key", ["", "test-secret-do-not-log"])
def test_installation_failure_without_report_is_not_a_scenario_failure(tmp_path: Path, key: str) -> None:
    result = _run_action(
        tmp_path,
        "http://127.0.0.1:1/v1",
        api_key_env="TEST_KEY",
        key=key,
        uvx_script='echo "uvx could not install package $TEST_KEY" >&2\nexit 1\n',
    )
    assert result["outputs"]["exit-code"] == "2"
    assert "uvx could not install package" in result["log"]
    assert "setup" in result["summary"] and not result["report"].exists()
    if key:
        assert key not in result["log"] + result["summary"]
        assert "***" in result["log"]


@needs_bash
@pytest.mark.parametrize("key", ["", "dummy-secret-at-cut-123"])
def test_legacy_cli_filters_both_streams_before_writing(tmp_path: Path, key: str) -> None:
    # 0.3.0 sends the table to stderr with --json -, potentially quoting a truncated key.
    fragment = key[:15] or "private-snippet"
    detail = (
        f"tool call 0: response.function_call_arguments.done has '{'x' * 65 + fragment}', the deltas add up to '{{}}'"
    )
    blob = json.dumps(
        {
            **SMALL_REPORT,
            "canitoolcall_version": "0.3.0",
            "outcomes": [
                {**o, "api": "responses", "detail": detail, "observed": {"content": "private-response"}}
                for o in SMALL_REPORT["outcomes"]
            ],
        }
    )
    result = _run_action(
        tmp_path,
        "http://127.0.0.1:1/v1",
        key=key,
        api_key_env="TEST_KEY",
        uvx_script=f"echo \"{detail} Bearer $TEST_KEY\" >&2\ncat <<'END'\n{blob}\nEND\nexit 1\n",
    )
    assert result["outputs"]["exit-code"] == "1"
    _assert_summary_only(result)
    assert "| responses | parallel-calls | pass | **fail** | - |" in result["summary"]
    evidence = result["report"].read_text(encoding="utf-8") + result["log"] + result["summary"]
    for value in [fragment, "private-response", "response.function_call_arguments", "Bearer", "finish_reason"]:
        assert value not in evidence


@needs_bash
@pytest.mark.parametrize("field", ["scenario_id", "status", "api", "stream", "check"])
def test_action_rejects_untrusted_summary_fields(tmp_path: Path, field: str) -> None:
    row = {**_outcome("single-call", "stream", "pass"), "api": "chat", field: "::warning::private-data"}
    blob = json.dumps({"outcomes": [row], "summary": {"pass": 1, "fail": 0, "error": 0, "skip": 0}})
    result = _run_action(
        tmp_path,
        "http://127.0.0.1:1/v1",
        uvx_script=f"echo 'private-data' >&2\ncat <<'END'\n{blob}\nEND\n",
    )
    assert result["outputs"]["exit-code"] == "2"
    assert not result["report"].exists()
    assert "validated probe summary" in result["log"]
    assert "private-data" not in result["log"] + result["summary"]
    assert "no report" in result["summary"]


@needs_bash
@pytest.mark.parametrize("args", ["--json raw.json", "--j=raw.json", "--summary-json raw.json", "--su raw.json"])
def test_action_owns_report_destination(mock_openai: Any, tmp_path: Path, args: str) -> None:
    result = _run_action(tmp_path, mock_openai.base_url, args=args)
    assert result["outputs"]["exit-code"] == "2"
    assert not mock_openai.requests
    assert not list((tmp_path / "work").iterdir())


@needs_bash
@pytest.mark.parametrize("path", ["*.json", "[ab].json", "a.json\n*.json", "../other.json", "!.json", "folder/"])
def test_action_rejects_globs_and_non_file_paths(mock_openai: Any, tmp_path: Path, path: str) -> None:
    result = _run_action(tmp_path, mock_openai.base_url, report_path=path)
    assert result["outputs"] == {"exit-code": "2"}
    assert not mock_openai.requests
    assert "json-report" in result["log"]
    assert "no report" in result["summary"]


def test_action_uploads_only_the_generated_report() -> None:
    steps = _action().split("\n    - ")
    uploads = [step for step in steps if "uses: actions/upload-artifact@" in step]
    assert len(uploads) == 1
    lines = uploads[0].splitlines()
    assert lines[0] == "if: inputs.artifact-name != '' && steps.probe.outputs.report != ''"
    assert [line.strip() for line in lines if "path:" in line] == ["path: ${{ steps.probe.outputs.report }}"]


@needs_bash
@pytest.mark.parametrize("symlink", ["file", "parent"])
def test_action_rejects_symlinked_destination(mock_openai: Any, tmp_path: Path, symlink: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "output.json"
    target.write_text("leave intact")
    work = tmp_path / "work"
    work.mkdir()
    if symlink == "file":
        (work / "output.json").symlink_to(target)
        path = "output.json"
    else:
        (work / "reports").symlink_to(outside, target_is_directory=True)
        path = "reports/output.json"
    result = _run_action(tmp_path, mock_openai.base_url, report_path=path)
    assert result["outputs"] == {"exit-code": "2"}
    assert not mock_openai.requests
    assert "without symlinks" in result["log"]
    assert "no report" in result["summary"]
    assert target.read_text() == "leave intact"


@needs_bash
def test_uv_failure_does_not_republish_old_report(mock_openai: Any, tmp_path: Path) -> None:
    result = _run_action(tmp_path, mock_openai.base_url, stale=True, uv_setup_failure=True)
    assert result["outputs"] == {"exit-code": "2"}
    assert "uv failed" in result["log"]
    assert "no report" in result["summary"]
    assert json.loads(result["report"].read_text(encoding="utf-8")) == SMALL_REPORT
    assert not mock_openai.requests


@needs_bash
def test_interrupted_report_does_not_print_cli_table(tmp_path: Path) -> None:
    result = _run_action(
        tmp_path,
        "http://127.0.0.1:1/v1",
        uvx_script=(
            "echo 'canitoolcall probe  private-server  model=private-model' >&2\necho 'private-detail' >&2\nexit 1\n"
        ),
    )
    assert result["outputs"] == {"exit-code": "2"}
    assert "private-" not in result["log"] + result["summary"]
    assert "before writing a JSON report" in result["log"]
