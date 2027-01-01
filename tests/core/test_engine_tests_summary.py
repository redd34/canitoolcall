"""The nightly engine-test counter (scripts/engine_tests_summary.py) and the --engine selector."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import engine_tests_summary

sys.path.pop(0)

ROOT = Path(__file__).resolve().parents[2]

JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">
<testcase classname="tests.adapters.test_vllm" name="test_ok" />
<testcase classname="tests.adapters.test_vllm" name="test_ok2" />
<testcase classname="tests.adapters.test_vllm" name="test_bad"><failure message="boom" /></testcase>
<testcase classname="tests.adapters.test_vllm" name="test_setup"><error message="fixture" /></testcase>
<testcase classname="tests.adapters.test_vllm" name="test_cache"><skipped message="not cached" /></testcase>
<testcase classname="tests.adapters.test_vllm" name="test_cache2"><skipped message="not cached" /></testcase>
</testsuite></testsuites>"""


def _run(tmp_path: Path, junit: str | None, code: int) -> tuple[int, dict[str, Any], str]:
    xml = tmp_path / "junit.xml"
    if junit is not None:
        xml.write_text(junit, encoding="utf-8")
    out, summary = tmp_path / "out" / "engine-tests" / "vllm.json", tmp_path / "summary.md"
    argv = ["--engine", "vllm", "--junit", str(xml), "--pytest-exit", str(code), "--json", str(out)]
    rc = engine_tests_summary.main([*argv, "--summary", str(summary)])
    return rc, json.loads(out.read_text(encoding="utf-8")), summary.read_text(encoding="utf-8")


def test_counts_passed_failed_errored_and_skipped(tmp_path: Path) -> None:
    rc, report, summary = _run(tmp_path, JUNIT, 1)
    assert rc == 1
    assert (report["executed"], report["passed"], report["failed"], report["skipped"]) == (4, 2, 2, 2)
    assert report["failures"] == ["tests.adapters.test_vllm::test_bad", "tests.adapters.test_vllm::test_setup"]
    assert report["skip_reasons"] == {"not cached": 2}
    assert "FAILED" in summary and "`tests.adapters.test_vllm::test_bad`" in summary


NO_FAILURES = JUNIT.replace('<failure message="boom" />', "").replace('<error message="fixture" />', "")


def test_all_passed_is_ok(tmp_path: Path) -> None:
    rc, report, summary = _run(tmp_path, NO_FAILURES.replace('<skipped message="not cached" />', ""), 0)
    assert rc == 0 and report["ok"] and report["problems"] == []
    assert summary.startswith("**vllm engine tests: ok.** 6 executed (6 passed, 0 failed), 0 skipped")


def test_a_skipped_test_is_a_problem(tmp_path: Path) -> None:
    rc, report, summary = _run(tmp_path, NO_FAILURES, 0)
    assert rc == 1 and report["problems"] == ["2 engine test(s) skipped although the engine set up"]
    assert "- skipped 2: not cached" in summary


def test_everything_skipped_is_an_unexpected_zero(tmp_path: Path) -> None:
    junit = '<testsuites><testsuite><testcase classname="t" name="x"><skipped message="env" /></testcase></testsuite>'
    junit += "</testsuites>"
    rc, report, _ = _run(tmp_path, junit, 0)
    assert rc == 1 and report["executed"] == 0 and report["skipped"] == 1
    assert any("unexpected zero" in p for p in report["problems"])


def test_missing_report_counts_as_zero(tmp_path: Path) -> None:
    rc, report, _ = _run(tmp_path, None, 4)
    assert rc == 1 and report["executed"] == 0
    assert len(report["problems"]) == 2


def test_pytest_error_without_failed_tests_still_fails(tmp_path: Path) -> None:
    junit = '<testsuites><testsuite><testcase classname="t" name="x" /></testsuite></testsuites>'
    rc, report, _ = _run(tmp_path, junit, 2)
    assert rc == 1 and report["problems"] == ["pytest exited 2"]


def test_engine_option_selects_only_that_engines_marked_tests() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--engine", "transformers"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    ids = [line for line in proc.stdout.splitlines() if "::" in line]
    assert ids and all(i.startswith("tests/adapters/test_transformers.py::") for i in ids)
