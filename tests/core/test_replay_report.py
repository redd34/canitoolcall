"""The replay report checks shared by both upstream-PR verifiers, on synthetic files only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import replay_report
from replay_report import Case


def write(out: Path, *payloads: bytes) -> Path:
    for i, payload in enumerate(payloads):
        (out / f"report-{i}.json").write_bytes(payload)
    return out


def document(value: object) -> bytes:
    return json.dumps(value).encode("utf-8")


def cases(*entries: tuple[object, object]) -> bytes:
    # Only the report fields the verifiers consume; these are not engine fixtures.
    return document({"cases": [{"fixture_id": key, "status": status} for key, status in entries]})


@pytest.mark.parametrize("code", [0, 1])
def test_accepts_a_complete_report_with_every_status(tmp_path: Path, code: int) -> None:
    statuses = ["pass", "soft_pass", "fail", "error", "unsupported"]
    write(tmp_path, cases(*((f"fam/{s}", s) for s in statuses)))
    assert replay_report.read_cases(tmp_path, code) == {f"fam/{s}": Case(s) for s in statuses}


@pytest.mark.parametrize("code", [2, 3, -9, 130])
def test_rejects_unsuccessful_replay_even_with_a_valid_report(tmp_path: Path, code: int) -> None:
    write(tmp_path, cases(("fam/a", "pass")))
    with pytest.raises(replay_report.ReportError, match=f"replay exited {code}$"):
        replay_report.read_cases(tmp_path, code)


@pytest.mark.parametrize(
    ("payloads", "message"),
    [
        pytest.param((), "exactly one results JSON file, found 0", id="missing-report"),
        pytest.param((cases(("fam/a", "pass")),) * 2, "exactly one results JSON file, found 2", id="multiple-reports"),
        pytest.param((b"{",), "cannot read results JSON", id="malformed-json"),
        pytest.param((b"\xff",), "cannot read results JSON", id="non-utf8"),
        pytest.param((document([]),), "nonempty cases list", id="report-not-object"),
        pytest.param((document({}),), "nonempty cases list", id="missing-cases"),
        pytest.param((document({"cases": {}}),), "nonempty cases list", id="cases-not-list"),
        pytest.param((document({"cases": None}),), "nonempty cases list", id="null-cases"),
        pytest.param((cases(),), "nonempty cases list", id="empty-cases"),
        pytest.param((document({"cases": ["fam/a"]}),), "case 0 must be an object", id="case-not-object"),
        pytest.param((document({"cases": [{"status": "pass"}]}),), "nonempty string fixture_id", id="missing-id"),
        pytest.param((cases(("", "pass")),), "nonempty string fixture_id", id="empty-id"),
        pytest.param((cases((" \t", "pass")),), "nonempty string fixture_id", id="blank-id"),
        pytest.param((cases((1, "pass")),), "nonempty string fixture_id", id="numeric-id"),
        pytest.param((cases(([], "pass")),), "nonempty string fixture_id", id="unhashable-id"),
        pytest.param((cases(("fam/a", "pass"), ("fam/a", "fail")),), "duplicate fixture_id", id="duplicate-id"),
        pytest.param((document({"cases": [{"fixture_id": "fam/a"}]}),), "invalid status", id="missing-status"),
        pytest.param((cases(("fam/a", "unknown")),), "invalid status", id="unknown-status"),
        pytest.param((cases(("fam/a", [])),), "invalid status", id="non-string-status"),
    ],
)
def test_rejects_incomplete_or_invalid_reports(tmp_path: Path, payloads: tuple[bytes, ...], message: str) -> None:
    write(tmp_path, *payloads)
    with pytest.raises(replay_report.ReportError, match=message):
        replay_report.read_cases(tmp_path, 0)


def test_report_errors_are_runtime_errors() -> None:
    # Both verifiers already turn RuntimeError into exit code 3.
    assert issubclass(replay_report.ReportError, RuntimeError)


def test_expected_selection_respects_replay_directory_and_all_requested_families(
    sample_fixtures_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = sample_fixtures_dir.parent
    monkeypatch.setenv("CANITOOLCALL_FIXTURES", sample_fixtures_dir.name)
    expected = {"qwen3-hermes/sample-parallel-reasoning"}
    assert replay_report.expected_ids(root, []) == expected
    assert replay_report.expected_ids(root, ["qwen3-hermes"]) == expected
    with pytest.raises(replay_report.ReportError, match="typo"):
        replay_report.expected_ids(root, ["qwen3-hermes", "typo"])


@pytest.mark.parametrize(
    "detail",
    [{"harness_error": "timeout"}, {"checks": [{"check": "expected_match", "strategy": "token", "status": "error"}]}],
)
def test_failure_cannot_mask_harness_error(tmp_path: Path, detail: dict) -> None:
    write(tmp_path, document({"cases": [{"fixture_id": "fam/a", "status": "fail", **detail}]}))
    base = replay_report.read_cases(tmp_path, 1)
    with pytest.raises(replay_report.ReportError, match="harness error at base: fam/a"):
        replay_report.compare(base, {"fam/a": Case("pass")}, {"fam/a"})


def test_support_changes_name_all_affected_fixtures() -> None:
    base = {"fam/a": Case("pass"), "fam/b": Case("unsupported")}
    head = {"fam/a": Case("unsupported"), "fam/b": Case("fail")}
    with pytest.raises(replay_report.ReportError, match="support coverage changed") as exc:
        replay_report.compare(base, head, set(base))
    assert "fam/a: pass -> unsupported" in str(exc.value)
    assert "fam/b: unsupported -> fail" in str(exc.value)


@pytest.mark.parametrize(
    "checks",
    [
        None,
        [None],
        [{}],
        [{"status": "fail"}],  # no check or strategy, so no mode to judge
        [{"check": "expected_match", "strategy": "token", "status": []}],
        [{"check": "expected_match", "strategy": "token", "status": "broken"}],
    ],
)
def test_invalid_nested_checks_stop_comparison(tmp_path: Path, checks: object) -> None:
    write(tmp_path, document({"cases": [{"fixture_id": "fam/a", "status": "fail", "checks": checks}]}))
    with pytest.raises(replay_report.ReportError, match="invalid checks"):
        replay_report.read_cases(tmp_path, 1)


def report(nonstream: str, stream: str, synthetic: str = "pass") -> bytes:
    """One case with the rows a real report has: a wrong parse in one mode also fails the cross-mode check."""
    rows = [
        ("expected_match", "nonstream", nonstream),
        ("expected_match", "token", stream),
        ("expected_match", "rand:1:8", synthetic),
        ("stream_equals_nonstream", "token", "pass" if nonstream == stream else "fail"),
    ]
    checks = [dict(zip(("check", "strategy", "status"), row, strict=True)) for row in rows]
    status = "fail" if "fail" in (nonstream, stream) else "pass"
    case = {"fixture_id": "fam/a", "status": status, "checks": checks}
    return document({"run": {"synthetic_strategies": ["rand:1:8"]}, "cases": [case]})


@pytest.mark.parametrize(
    ("base", "head", "line", "fixed", "regressed"),
    [
        (("pass", "fail"), ("fail", "fail"), "fail -> fail (non-streaming pass -> fail)", 0, 1),
        (("fail", "pass"), ("fail", "fail"), "fail -> fail (streaming pass -> fail)", 0, 1),
        (("fail", "pass"), ("pass", "fail"), "fail -> fail (non-streaming fail -> pass, streaming pass -> fail)", 0, 1),
        (("pass", "pass"), ("fail", "pass"), "pass -> fail (non-streaming pass -> fail)", 0, 1),
        (("fail", "fail"), ("pass", "fail"), "fail -> fail (non-streaming fail -> pass)", 0, 0),
        (("fail", "pass"), ("pass", "pass"), "fail -> pass (non-streaming fail -> pass)", 1, 0),
        (("pass", "pass", "pass"), ("pass", "pass", "fail"), None, 0, 0),  # a synthetic stream never counts
    ],
)
def test_regressions_are_judged_per_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    base: tuple[str, ...],
    head: tuple[str, ...],
    line: str | None,
    fixed: int,
    regressed: int,
) -> None:
    sides = []
    for name, verdicts in (("base", base), ("head", head)):
        (tmp_path / name).mkdir()
        sides.append(replay_report.read_cases(write(tmp_path / name, report(*verdicts)), 1))
    result = replay_report.compare(*sides, {"fam/a"})
    assert (result["fixed"], result["regressed"]) == (fixed, regressed)
    replay_report.print_comparison(result)
    assert capsys.readouterr().out.splitlines()[1:] == ([f"  fam/a: {line}"] if line else [])


def test_identical_extra_fixture_on_both_sides_is_rejected() -> None:
    results = {"fam/a": Case("pass"), "fam/b": Case("pass")}
    with pytest.raises(replay_report.ReportError, match="unexpected at both revisions: fam/b"):
        replay_report.compare(results, results, {"fam/a"})


def test_matching_inventories_in_any_order_pass() -> None:
    replay_report.check_inventories({"a": "pass", "b": "fail"}, {"b": "pass", "a": "error"})


@pytest.mark.parametrize(
    ("head", "lines"),
    [
        pytest.param({"a": "pass"}, ["missing at head: b"], id="missing"),
        pytest.param({"a": "pass", "b": "pass", "c": "fail"}, ["added at head: c"], id="added"),
        pytest.param({"a": "pass", "c": "pass"}, ["missing at head: b", "added at head: c"], id="same-size"),
        pytest.param({}, ["missing at head: a, b"], id="empty-head"),
    ],
)
def test_rejects_mismatched_inventories(head: dict[str, str], lines: list[str]) -> None:
    with pytest.raises(replay_report.ReportError) as raised:
        replay_report.check_inventories({"a": "pass", "b": "pass"}, head)
    assert str(raised.value).splitlines() == [
        "base and head fixture inventories differ; comparison is incomplete",
        *lines,
    ]
