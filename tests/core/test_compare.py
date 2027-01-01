"""`canitoolcall compare`: what changed between two runs, and when it must refuse to say."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from canitoolcall.cli import EXIT_ERROR, EXIT_FAILURES, EXIT_OK, main
from canitoolcall.compare import CompareError, compare_runs, render_text
from canitoolcall.fixtures import fixtures_digest, load_fixtures
from canitoolcall.results import CaseResult, CheckResult, EngineInfo, RunInfo, RunResults, Status

P, S, F, U, E = Status.PASS, Status.SOFT_PASS, Status.FAIL, Status.UNSUPPORTED, Status.ERROR
FAMILY = "qwen3-hermes"
FIXTURES = {f.id: f for f in load_fixtures(families=[FAMILY])}
A, B, C = f"{FAMILY}/single-call-no-thinking", f"{FAMILY}/numeric-arguments", f"{FAMILY}/long-arguments"

Verdict = Status | tuple[Status, Status]
"""One status for both modes, or (non-streaming, streaming)."""


def make_case(fixture_id: str, verdict: Verdict) -> CaseResult:
    if verdict is U:
        return CaseResult(fixture_id, FAMILY, U, reason="no parser")
    nonstream, stream = verdict if isinstance(verdict, tuple) else (verdict, verdict)
    checks = (
        CheckResult("expected_match", "nonstream", nonstream, "nonstream detail"),
        CheckResult("expected_match", "token", stream, "stream detail"),
        # As in real reports: this row has a streaming strategy, but a wrong non-streaming parse fails it too.
        CheckResult("stream_equals_nonstream", "token", P if nonstream is stream else F, "cross-mode detail"),
    )
    worst = next(s for s in (F, E, S, P) if s in (nonstream, stream))
    return CaseResult(fixture_id, FAMILY, worst, checks)


def make_run(verdicts: Mapping[str, Verdict], version: str = "1.0", **run_fields: Any) -> RunResults:
    info = RunInfo(
        started_at="2026-12-22T00:00:00Z",
        finished_at="2026-12-22T00:01:00Z",
        platform="linux-x86_64",
        python="3.12",
        fixtures_digest=fixtures_digest(FIXTURES[i] for i in verdicts),
        strategies=("token",),
        normalization="soft-v1",
    )
    return RunResults(
        canitoolcall_version="0.4.0",
        engine=EngineInfo("vllm", version),
        run=replace(info, **run_fields),
        cases=tuple(make_case(i, v) for i, v in verdicts.items()),
    )


@pytest.mark.parametrize(
    ("base", "head", "kind"),
    [
        (P, F, "regressed"),
        (S, F, "regressed"),
        ((P, F), (F, F), "regressed"),  # still fails overall, but non-streaming users just broke
        ((F, P), (F, F), "regressed"),  # the same for streaming users
        ((F, P), (P, F), "regressed"),  # one mode fixed does not excuse the other
        (P, U, "lost"),
        (F, U, "lost"),
        (P, S, "weaker"),
        (F, S, "fixed"),
        ((F, F), (P, F), "improved"),
        (S, P, "improved"),
        (U, F, "gained"),
        (F, F, None),
        (U, U, None),
    ],
)
def test_change_kinds(base: Verdict, head: Verdict, kind: str | None) -> None:
    result = compare_runs(make_run({A: base, B: P}), make_run({A: head, B: P}, "2.0"))
    assert [c.kind for c in result.changes] == ([kind] if kind else [])
    assert result.breaking is (kind in ("regressed", "lost"))


def test_change_names_the_mode_reason_scenario_and_models() -> None:
    (change,) = compare_runs(make_run({A: P}), make_run({A: (P, F)}, "2.0")).changes
    assert change.modes == {
        "non-streaming": ("pass", "pass"),
        "streaming": ("pass", "fail"),
        "cross-mode": ("pass", "fail"),
    }
    assert change.detail == "expected_match: stream detail"
    assert change.scenario == "Single call"
    assert change.models == FIXTURES[A].models


def test_a_non_streaming_regression_is_not_blamed_on_streaming() -> None:
    (change,) = compare_runs(make_run({A: P}), make_run({A: (F, P)}, "2.0")).changes
    assert change.kind == "regressed"
    assert change.modes == {
        "non-streaming": ("pass", "fail"),
        "streaming": ("pass", "pass"),
        "cross-mode": ("pass", "fail"),
    }
    assert change.detail == "expected_match: nonstream detail"


def test_a_failure_only_between_the_modes_still_regresses() -> None:
    base = make_run({A: P})
    checks = (*base.cases[0].checks[:2], CheckResult("split_invariance", "*", F, "streams differ"))
    head = replace(make_run({A: P}, "2.0"), cases=(CaseResult(A, FAMILY, F, checks),))
    result = compare_runs(base, head)
    (change,) = result.changes
    assert (change.kind, change.detail) == ("regressed", "split_invariance: streams differ")
    assert "    non-streaming still pass; streaming still pass; cross-mode pass -> fail\n" in render_text(result)


def skip(run: RunResults, strategy: str) -> RunResults:
    return replace(run, cases=tuple(replace(c, skipped_strategies={strategy: "no ids"}) for c in run.cases))


def test_refuses_a_strategy_skipped_in_one_run_only() -> None:
    base, head = make_run({A: F}), make_run({A: P}, "2.0")
    for pair in ((base, skip(head, "special")), (skip(base, "special"), head)):
        with pytest.raises(CompareError, match=f"skipped in one run only.*{A}"):
            compare_runs(*pair)
    # No difference between the runs, or one that never counts toward a verdict.
    assert compare_runs(skip(base, "special"), skip(head, "special")).counts["fixed"] == 1
    assert compare_runs(base, skip(head, "char:0")).counts["fixed"] == 1


def test_synthetic_strategies_never_make_a_regression() -> None:
    synthetic = {"synthetic_strategies": ("token",)}
    result = compare_runs(make_run({A: P}, **synthetic), make_run({A: (P, F)}, "2.0", **synthetic))
    assert result.changes == ()


def test_model_filter_separates_direct_from_shared_evidence() -> None:
    shared = next(f for f in FIXTURES.values() if len(f.models) > 1)
    reference, other = shared.models[:2]
    base, head = make_run({shared.id: P}), make_run({shared.id: F}, "2.0")
    for model, basis in ((reference, "direct"), (other.upper(), "shared")):
        result = compare_runs(base, head, models=[model])
        assert [(m.basis, m.breaking) for m in result.models] == [(basis, 1)]
    with pytest.raises(CompareError, match="no compared fixture lists model"):
        compare_runs(base, head, models=["acme/unknown"])


def test_overlapping_selections_compare_only_shared_fixtures() -> None:
    result = compare_runs(make_run({A: P, B: P}), make_run({B: F, C: P}, "2.0"))
    assert (result.compared, result.only_base, result.only_head) == (1, (A,), (C,))
    assert [c.fixture_id for c in result.changes] == [B]


@pytest.mark.parametrize(
    ("base", "head", "message"),
    [
        (make_run({A: P}), make_run({B: P}), "no fixture in common"),
        (make_run({A: P}), make_run({A: P}, fixtures_digest="0" * 64), "fixtures may differ"),
        (make_run({A: P}), make_run({A: P}, normalization="soft-v2"), "normalization"),
        (make_run({A: P}), make_run({A: P}, strategies=("one",)), "strategies"),
        (make_run({A: P}, checks=("x",)), make_run({A: P}, checks=("y",)), "checks"),
        (make_run({A: P}), make_run({A: (F, E)}), "harness error"),  # a fail outranks the error in the status
        (make_run({A: P}), replace(make_run({A: P}), cases=(CaseResult(A, FAMILY, E),)), "harness error"),
        (make_run({A: U}), make_run({A: U}), "no parser verdict"),
    ],
)
def test_refuses_runs_that_cannot_be_compared(base: RunResults, head: RunResults, message: str) -> None:
    with pytest.raises(CompareError, match=message):
        compare_runs(base, head)


def test_same_engine_version_is_not_blamed_on_the_engine() -> None:
    result = compare_runs(make_run({A: P}), make_run({A: F}))
    assert any("same engine version" in n for n in result.notes)
    assert not any("same engine version" in n for n in compare_runs(make_run({A: P}), make_run({A: F}, "2.0")).notes)


def write(run: RunResults, path: Path) -> str:
    return str(run.write(path))


def test_cli_exit_codes_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = write(make_run({A: P, B: F}), tmp_path / "base.json")
    worse = write(make_run({A: F, B: F}, "2.0"), tmp_path / "worse.json")
    better = write(make_run({A: P, B: P}, "2.0"), tmp_path / "better.json")

    assert main(["compare", base, worse]) == EXIT_FAILURES
    out = capsys.readouterr().out
    assert "vllm 1.0 -> 2.0" in out and A in out and "1 regressed" in out
    assert main(["compare", base, better]) == EXIT_OK
    assert main(["compare", base, better, "--fail-on", "any"]) == EXIT_FAILURES
    assert main(["compare", base, worse, "--fail-on", "never"]) == EXIT_OK
    capsys.readouterr()

    assert main(["compare", base, worse, "--json"]) == EXIT_FAILURES
    data = json.loads(capsys.readouterr().out)
    (pair,) = data["comparisons"]
    assert (data["breaking"], pair["counts"]["regressed"], pair["changes"][0]["fixture_id"]) == (True, 1, A)

    assert main(["compare", base, str(tmp_path / "missing.json")]) == EXIT_ERROR
    assert "missing.json: cannot read: No such file or directory" in capsys.readouterr().err


def test_cli_pairs_directories_by_engine(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sglang = EngineInfo("sglang", "1.0")
    write(make_run({A: P}), tmp_path / "old" / "vllm.json")
    write(replace(make_run({A: P}), engine=sglang), tmp_path / "old" / "sglang.json")
    write(make_run({A: P}, "2.0"), tmp_path / "new" / "vllm.json")
    # An engine that vanished cannot be reported as unbroken.
    assert main(["compare", str(tmp_path / "old"), str(tmp_path / "new")]) == EXIT_ERROR
    assert "sglang" in capsys.readouterr().err
    assert main(["compare", str(tmp_path / "old"), str(tmp_path / "new"), "--engine", "vllm"]) == EXIT_OK
