"""Checks for model diagnostics using recorded fixture metadata and in-memory test results."""

from __future__ import annotations

import pytest

from canitoolcall.breakdowns import model_breakdown
from canitoolcall.fixtures import Fixture, load_fixtures
from canitoolcall.matrix import _environment, case_status, default_templates_dir
from canitoolcall.results import CaseResult, CheckResult, Status


@pytest.fixture(scope="module")
def corpus() -> dict[str, Fixture]:
    return {f.id: f for f in load_fixtures(families=["qwen3-hermes", "glm"])}


def test_each_fixture_counts_once_per_mode_with_checks(corpus: dict[str, Fixture]) -> None:
    family = "qwen3-hermes"
    cases = [
        CaseResult(
            f"{family}/single-call-no-thinking",
            family,
            Status.FAIL,
            (
                CheckResult("expected_match", "nonstream", Status.PASS),
                CheckResult("expected_match", "one", Status.PASS),
                CheckResult("expected_match", "token", Status.SOFT_PASS),
                CheckResult("arguments_json", "token", Status.PASS),
                CheckResult("stream_equals_nonstream", "one", Status.PASS),
                CheckResult("split_invariance", "*", Status.FAIL),
            ),
        ),
        CaseResult(
            f"{family}/numeric-arguments",
            family,
            Status.ERROR,
            (
                CheckResult("expected_match", "nonstream", Status.PASS),
                CheckResult("arguments_schema", "nonstream", Status.ERROR),
                CheckResult("expected_match", "token", Status.UNSUPPORTED),
            ),
            skipped_strategies={"one": "worker skipped <one>"},
        ),
        CaseResult(f"{family}/long-arguments", family, Status.UNSUPPORTED),
        CaseResult(f"{family}/nested-json-deep", family, Status.ERROR, harness_error="worker timed out"),
    ]
    report = model_breakdown(cases, corpus, ())
    row = report.scenarios["Single call"]
    assert row.fixtures == 4
    assert row.modes == {
        "Non-streaming": {"pass": 1, "error": 1},
        "Realistic streaming": {"soft_pass": 1},
        "Cross-mode": {"fail": 1},
    }
    assert report.skipped == {"one": (1, "worker skipped <one>")}
    html = _environment(default_templates_dir()).get_template("_breakdowns.html").render(breakdown=report)
    assert "1/2" in html and "1 soft pass" in html and "1 fail" in html and "1 error" in html
    assert "worker skipped &lt;one&gt;" in html
    assert "Synthetic stress" not in report.columns


def test_stress_is_separate_even_for_cross_mode_checks(corpus: dict[str, Fixture]) -> None:
    case = CaseResult(
        "qwen3-hermes/parallel-two-calls-thinking",
        "qwen3-hermes",
        Status.FAIL,
        (
            CheckResult("expected_match", "token", Status.PASS),
            CheckResult("stream_equals_nonstream", "token", Status.PASS),
            CheckResult("stream_equals_nonstream", "one", Status.FAIL),
            CheckResult("arguments_json", "char:9", Status.SOFT_PASS),
        ),
    )
    synthetic = ("one",)
    report = model_breakdown([case], corpus, synthetic)
    assert report.columns[-1] == "Synthetic stress"
    assert report.scenarios["Parallel calls with reasoning"].modes == {
        "Realistic streaming": {"pass": 1},
        "Cross-mode": {"pass": 1},
        "Synthetic stress": {"fail": 1},
    }
    assert case_status(case, synthetic) is Status.PASS


def test_recovery_with_expected_parse_is_a_separate_scenario(corpus: dict[str, Fixture]) -> None:
    ids = [
        "qwen3-hermes/truncated-second-parallel-call",
        "qwen3-hermes/truncated-mid-arguments-thinking",
        "glm/glm47-missing-last-close-arg-value",
        "qwen3-hermes/no-call-thinking",
    ]
    cases = [CaseResult(fid, corpus[fid].family, Status.UNSUPPORTED) for fid in ids]
    report = model_breakdown(cases, corpus, ())
    assert {label: row.fixtures for label, row in report.scenarios.items()} == {
        "Recovery · truncated": 2,
        "Recovery · malformed": 1,
        "No call with reasoning": 1,
    }
    assert not any(row.modes for row in report.scenarios.values())
