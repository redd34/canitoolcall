"""Exercise the promotion gate with temporary synthetic reports, never published results."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from canitoolcall.adapters import ENGINES
from canitoolcall.fixtures import Fixture, fixtures_digest, load_fixtures
from canitoolcall.results import CaseResult, CheckResult, EngineInfo, RunInfo, RunResults, Status

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import validate_nightly

sys.path.pop(0)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def corpus(tmp_path_factory: pytest.TempPathFactory, sample_fixtures_dir: Path) -> Path:
    """The sample fixture and a copy of it. The copy passes in every report, unless a test says otherwise."""
    root = tmp_path_factory.mktemp("corpus") / "fixtures"
    shutil.copytree(sample_fixtures_dir, root)
    (path,) = root.glob("*/*.jsonl")
    record = json.loads(path.read_text(encoding="utf-8"))
    lines = [json.dumps(r) + "\n" for r in (record, {**record, "id": "qwen3-hermes/passes"})]
    path.write_text("".join(lines), encoding="utf-8")
    return root


@pytest.fixture
def reports(tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(validate_nightly, "FIXTURES", corpus)
    fx, other = load_fixtures([corpus])
    timestamp = "2026-01-01T00:00:00Z"
    info = RunInfo(
        timestamp, timestamp, "test", "3.12", fixtures_digest([fx, other]), ("token",), "test", track="release"
    )
    check = CheckResult("expected_match", "nonstream", Status.FAIL)
    failed = CaseResult(fx.id, fx.family, Status.FAIL, checks=(check,))
    unsupported = CaseResult(fx.id, fx.family, Status.UNSUPPORTED, reason="test")
    for engine in ENGINES:
        passed = CaseResult(other.id, other.family, Status.PASS)
        cases = (unsupported if engine == "transformers" else failed, passed)
        run = RunResults("test", EngineInfo(engine, "test"), info, cases)
        run.write(tmp_path / f"{engine}.json")
    return tmp_path


def test_accepts_parser_failures_and_unsupported(reports: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert validate_nightly.main(["--results", str(reports)]) == 0
    output = capsys.readouterr().out
    assert "7 engine reports" in output
    assert "6 parser failures, 0 harness errors" in output


def test_engine_test_counts_beside_reports_are_ignored(reports: Path) -> None:
    # The nightly job uploads engine-tests/<engine>.json with the reports; only top-level files are results.
    (reports / "engine-tests").mkdir()
    (reports / "engine-tests" / "vllm.json").write_text('{"engine": "vllm", "executed": 22}')
    assert "7 engine reports" in validate_nightly.validate_nightly(reports, [])


def test_optional_requires_explicit_skip(reports: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--results", str(reports)]
    skip = ["--skip", "mlx_lm"]
    assert validate_nightly.main(args + skip) == 1
    assert "report for skipped engine mlx_lm" in capsys.readouterr().err
    (reports / "mlx_lm.json").unlink()
    assert validate_nightly.main(args) == 1
    assert "missing report(s): mlx_lm" in capsys.readouterr().err
    assert validate_nightly.main(args + skip) == 0
    assert "skipped: mlx_lm" in capsys.readouterr().out
    assert validate_nightly.main(args + skip + skip) == 1
    assert "duplicate engine skip" in capsys.readouterr().err


@pytest.mark.parametrize("engine", ["sglang", "unknown"])
def test_cannot_waive_required_or_unknown_engine(reports: Path, engine: str) -> None:
    with pytest.raises(ValueError, match="cannot skip"):
        validate_nightly.validate_nightly(reports, [engine])


def test_committed_snapshot_may_predate_an_engine(reports: Path, tmp_path: Path) -> None:
    (reports / "vllm_rust.json").unlink()
    args = ["--results", str(reports), "--predates", "vllm_rust"]
    assert validate_nightly.main(args) == 0
    (reports / "ollama.json").unlink()
    assert validate_nightly.main(args) == 1  # every other engine is still required
    with pytest.raises(SystemExit):
        validate_nightly.main([*args, "--attempt-out", str(tmp_path / "attempt.json")])


def test_only_a_committed_snapshot_may_lack_the_track(reports: Path) -> None:
    (reports / "vllm_rust.json").unlink()
    path = reports / "ollama.json"
    data = json.loads(path.read_text())
    data["run"]["track"] = None
    snapshot = ["--results", str(reports), "--predates", "vllm_rust"]
    for pin, code in (("test", 0), ("other", 1)):
        data["engine"]["details"]["pinned_version"] = pin
        path.write_text(json.dumps(data))
        assert validate_nightly.main(snapshot) == code
    data["engine"]["details"]["pinned_version"] = "test"
    path.write_text(json.dumps(data))
    problems = validate_nightly.check_nightly(reports, [])[1]
    assert any("ollama: ran version test, which is not the pinned release" in p for p in problems)


def test_missing_required_engine(reports: Path) -> None:
    (reports / "ollama.json").unlink()
    with pytest.raises(ValueError, match=r"missing report.*ollama"):
        validate_nightly.validate_nightly(reports, [])


def test_duplicate_engine_even_with_another_version(reports: Path) -> None:
    data = json.loads((reports / "vllm.json").read_text())
    data["engine"]["version"] = "second"
    (reports / "second.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate report for vllm"):
        validate_nightly.validate_nightly(reports, [])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["engine"].update(name="unexpected"), "unexpected engine"),
        (lambda d: d["cases"].append(d["cases"][0]), "duplicate fixture"),
        (lambda d: d["cases"].clear(), "missing 2 fixture"),
        (lambda d: d["cases"][0].update(fixture_id="qwen3-hermes/unexpected"), "unexpected fixture"),
        (lambda d: d["cases"][0].update(family="other"), "wrong family"),
        (lambda d: d["run"].update(fixtures_digest="0" * 64), "fixture digest differs"),
        (lambda d: d["run"].update(track=None), "ran version test, which is not the pinned release"),
        (lambda d: d["run"].update(track="development"), "ran version test, which is not the pinned release"),
        (lambda d: d["cases"][0].update(status="error"), "harness error"),
        (lambda d: d["cases"][0].update(harness_error="timeout"), "harness error"),
        (
            lambda d: d["cases"][0]["checks"].append(
                {"check": "arguments_schema", "strategy": "token", "status": "error"}
            ),
            "harness error",
        ),
        (lambda d: d["summary"]["totals"].update(error=1), "summary differs"),
        (lambda d: d["engine"].pop("version"), "invalid results"),
    ],
)
def test_invalid_report(reports: Path, mutate: Callable[[dict], object], message: str) -> None:
    path = reports / "ollama.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        validate_nightly.validate_nightly(reports, [])


def test_shared_but_wrong_digest_is_rejected(reports: Path) -> None:
    for path in reports.glob("*.json"):
        data = json.loads(path.read_text())
        data["run"]["fixtures_digest"] = "0" * 64
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fixture digest differs"):
        validate_nightly.validate_nightly(reports, [])


def test_malformed_report(reports: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (reports / "vllm.json").write_text("{")
    assert validate_nightly.main(["--results", str(reports)]) == 1
    assert "vllm.json: cannot load report" in capsys.readouterr().err


def _attempt(reports: Path, *args: str) -> tuple[int, dict]:
    out = reports.parent / "attempt.json"
    code = validate_nightly.main(["--results", str(reports), "--attempt-out", str(out), *args])
    return code, json.loads(out.read_text())


def test_attempt_record_for_a_complete_night(reports: Path) -> None:
    (reports / "mlx_lm.json").unlink()
    code, record = _attempt(reports, "--skip", "mlx_lm", "--attempt-url", "https://github.com/o/r/actions/runs/1")
    assert code == 0 and record["url"] == "https://github.com/o/r/actions/runs/1"
    assert record["engines"] == {e: "unavailable" if e == "mlx_lm" else "published" for e in ENGINES}
    assert record["attempted_at"].endswith("Z")


def test_attempt_record_withholds_an_incomplete_night(reports: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (reports / "ollama.json").unlink()
    (reports / "vllm.json").write_text("{")
    code, record = _attempt(reports)
    assert code == 1
    assert record["engines"]["ollama"] == record["engines"]["vllm"] == "failed"
    assert {e for e, o in record["engines"].items() if o == "withheld"} == ENGINES.keys() - {"ollama", "vllm"}
    err = capsys.readouterr().err
    assert "vllm.json: cannot load report" in err and "Also: missing report(s): ollama" in err


def test_attempt_record_withholds_when_an_engine_job_failed(reports: Path) -> None:
    code, record = _attempt(reports, "--engine-jobs", "failure")
    assert code == 0  # the workflow reports the job result itself
    assert set(record["engines"].values()) == {"withheld"}


# --------------------------------------------------------------------------- status changes since the published results


def _write(
    directory: Path,
    engine: str,
    fixtures: list[Fixture],
    status: Status,
    commit: str | None = "a" * 40,
    last: Status = Status.PASS,
) -> None:
    """A report where every fixture has ``status``, except the last one."""
    timestamp = "2026-01-01T00:00:00Z"
    info = RunInfo(timestamp, timestamp, "test", "3.12", fixtures_digest(fixtures), ("token",), "test", track="release")
    statuses = [status] * (len(fixtures) - 1) + [last]
    cases = tuple(CaseResult(fx.id, fx.family, s, reason="test") for fx, s in zip(fixtures, statuses, strict=True))
    RunResults("test", EngineInfo(engine, "1.0", commit), info, cases).write(directory / f"{engine}.json")


def _edit(path: Path, change: Callable[[RunResults], RunResults]) -> None:
    change(RunResults.from_dict(json.loads(path.read_text()))).write(path)


@pytest.fixture
def nights(tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``published/`` and ``tonight/``: every engine passes both fixtures at the same pin in both."""
    monkeypatch.setattr(validate_nightly, "FIXTURES", corpus)
    monkeypatch.setattr(validate_nightly, "ACKNOWLEDGED", tmp_path / "acknowledged_changes.jsonl")
    (tmp_path / "acknowledged_changes.jsonl").touch()
    for night in ("published", "tonight"):
        (tmp_path / night).mkdir()
        for engine in ENGINES:
            _write(tmp_path / night, engine, load_fixtures([corpus]), Status.PASS)
    return tmp_path


def _tonight(nights: Path, engine: str, status: Status, commit: str | None = "a" * 40) -> None:
    _write(nights / "tonight", engine, load_fixtures([validate_nightly.FIXTURES]), status, commit)


def _compare(nights: Path, *args: str) -> int:
    return validate_nightly.main(["--results", str(nights / "tonight"), "--previous", str(nights / "published"), *args])


def _acknowledge(nights: Path, **changes: object) -> None:
    fx, _ = load_fixtures([validate_nightly.FIXTURES])
    entry = {
        "engine": "vllm",
        "version": "1.0",
        "commit": "a" * 40,
        "from": "pass",
        "to": "fail",
        "fixtures": [fx.id],
        "reason": "the check was wrong",
        "link": "https://github.com/redd34/canitoolcall/pull/1",
    }
    (nights / "acknowledged_changes.jsonl").write_text(json.dumps({**entry, **changes}) + "\n")


def test_unchanged_statuses_pass(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _compare(nights) == 0
    assert capsys.readouterr().out.count("same pin: no status change(s) in 2 shared fixtures") == len(ENGINES)


def test_without_published_results_the_summary_says_nothing_was_checked(
    nights: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert validate_nightly.main(["--results", str(nights / "tonight")]) == 0
    assert "Status changes were not checked" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (Status.PASS, Status.FAIL),
        (Status.FAIL, Status.PASS),
        (Status.PASS, Status.UNSUPPORTED),
        (Status.UNSUPPORTED, Status.FAIL),
        (Status.PASS, Status.SOFT_PASS),
    ],
)
def test_any_change_at_the_same_pin_blocks(
    nights: Path, capsys: pytest.CaptureFixture[str], old: Status, new: Status
) -> None:
    _write(nights / "published", "vllm", load_fixtures([validate_nightly.FIXTURES]), old)
    _tonight(nights, "vllm", new)
    assert _compare(nights) == 1
    out, err = capsys.readouterr()
    assert "vllm: 1 unacknowledged status change(s) at the unchanged pin 1.0 (commit aaaaaaaaaaaa)" in err
    assert f"{old.value} -> {new.value} (**not acknowledged**): 1: " in out


@pytest.mark.parametrize("status", [Status.FAIL, Status.UNSUPPORTED])
@pytest.mark.parametrize("case", ["same pin", "new pin", "new engine", "not compared"])
def test_a_report_where_nothing_passes_is_refused(
    nights: Path, capsys: pytest.CaptureFixture[str], case: str, status: Status
) -> None:
    fixtures = load_fixtures([validate_nightly.FIXTURES])
    _write(nights / "tonight", "vllm", fixtures, status, ("b" if case == "new pin" else "a") * 40, last=status)
    if case == "new engine":
        (nights / "published" / "vllm.json").unlink()
    args = [] if case == "not compared" else ["--previous", str(nights / "published")]
    assert validate_nightly.main(["--results", str(nights / "tonight"), *args]) == 1
    assert "vllm: no fixture passes" in capsys.readouterr().err


def test_printed_entry_passes_only_once_it_has_a_reason_and_a_link(
    nights: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _tonight(nights, "vllm", Status.FAIL)
    assert _compare(nights) == 1
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    acknowledged = nights / "acknowledged_changes.jsonl"
    acknowledged.write_text(line + "\n")
    assert _compare(nights) == 1
    assert "acknowledged_changes.jsonl line 1: $.reason" in capsys.readouterr().err
    entry = {**json.loads(line), "reason": "why", "link": "https://example.com/pull/1"}
    acknowledged.write_text(json.dumps(entry) + "\n")
    assert _compare(nights) == 0
    assert "pass -> fail (acknowledged, line 1): 1: " in capsys.readouterr().out


@pytest.mark.parametrize(
    "changes",
    [
        {"engine": "sglang"},
        {"version": "2.0"},
        {"commit": "b" * 40},
        {"commit": None},
        {"from": "soft_pass"},
        {"to": "unsupported"},
    ],
)
def test_acknowledgement_covers_only_its_pin_and_transition(
    nights: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, object]
) -> None:
    _tonight(nights, "vllm", Status.FAIL)
    _acknowledge(nights, **changes)
    assert _compare(nights) == 1
    out, err = capsys.readouterr()
    assert "vllm: 1 unacknowledged" in err and "matched nothing tonight" in out


def test_acknowledgement_covers_only_the_fixtures_it_lists(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixtures = load_fixtures([validate_nightly.FIXTURES])
    _write(nights / "published", "vllm", fixtures, Status.FAIL, last=Status.FAIL)
    _write(nights / "tonight", "vllm", fixtures, Status.SOFT_PASS, last=Status.SOFT_PASS)
    _acknowledge(nights, **{"from": "fail", "to": "soft_pass"})
    assert _compare(nights) == 1
    out, err = capsys.readouterr()
    assert "vllm: 1 unacknowledged" in err
    (entry,) = [json.loads(ln) for ln in out.splitlines() if ln.startswith("{")]
    assert entry["fixtures"] == [fixtures[1].id]


def test_acknowledgement_that_matches_nothing_is_a_note(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _acknowledge(nights)
    assert _compare(nights) == 0
    assert "line 1 (vllm 1.0, pass -> fail) matched nothing tonight" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"engine": "unknown"}, "$.engine"),
        ({"fixtures": ["qwen3-hermes/unknown"]}, "unknown fixture qwen3-hermes/unknown"),
        ({"fixtures": []}, "$.fixtures"),
        ({"reason": " "}, "$.reason"),
        ({"link": ""}, "$.link"),
        ({"to": "pass"}, "from and to are the same status"),
        ({"to": "error"}, "$.to"),
        ({"note": "extra"}, "'note' was unexpected"),
    ],
)
def test_invalid_acknowledgement_blocks(
    nights: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, object], message: str
) -> None:
    _acknowledge(nights, **changes)
    assert _compare(nights) == 1
    err = capsys.readouterr().err
    assert "acknowledged_changes.jsonl line 1: " in err and message in err


def test_committed_acknowledgements_are_valid() -> None:
    inventory = [fx.id for fx in load_fixtures([ROOT / "fixtures"])]
    validate_nightly.load_acknowledgements(ROOT / "scripts" / "acknowledged_changes.jsonl", inventory)


@pytest.mark.parametrize("commit", [None, "b" * 40])
def test_changed_pin_lists_changes_and_passes(
    nights: Path, capsys: pytest.CaptureFixture[str], commit: str | None
) -> None:
    _tonight(nights, "vllm", Status.FAIL, commit)
    assert _compare(nights) == 0
    out = capsys.readouterr().out
    assert "pin changed from 1.0 (commit aaaaaaaaaaaa), so only lost support blocks: 1 status change(s)" in out
    assert "  - pass -> fail: 1: " in out and "acknowledge" not in out


def test_lost_support_at_a_changed_pin_blocks_until_acknowledged(
    nights: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _tonight(nights, "vllm", Status.UNSUPPORTED, "b" * 40)
    assert _compare(nights) == 1
    out, err = capsys.readouterr()
    assert "vllm: 1 passing fixture(s) became unsupported at the new pin 1.0 (commit bbbbbbbbbbbb)" in err
    (entry,) = [json.loads(ln) for ln in out.splitlines() if ln.startswith("{")]
    assert (entry["commit"], entry["from"], entry["to"]) == ("b" * 40, "pass", "unsupported")
    _acknowledge(nights, commit="b" * 40, to="unsupported")
    assert _compare(nights) == 0
    assert "pass -> unsupported (acknowledged, line 1): 1: " in capsys.readouterr().out


def test_same_pin_is_preferred_over_a_newer_published_version(nights: Path) -> None:
    path = nights / "published" / "newer.json"
    _tonight(nights, "vllm", Status.FAIL)
    shutil.copy(nights / "tonight" / "vllm.json", path)  # the newer column already has tonight's status
    later = "2026-01-02T00:00:00Z"
    _edit(path, lambda r: replace(r, engine=EngineInfo("vllm", "2.0"), run=replace(r.run, finished_at=later)))
    assert _compare(nights) == 1


def test_changed_corpus_at_the_same_pin_still_blocks(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def older(run: RunResults) -> RunResults:
        removed = replace(run.cases[0], fixture_id="qwen3-hermes/removed")
        return replace(run, run=replace(run.run, fixtures_digest="0" * 64), cases=(*run.cases, removed))

    _edit(nights / "published" / "vllm.json", older)
    assert _compare(nights) == 0  # an added or removed fixture alone never blocks
    assert "removed fixtures: 1: qwen3-hermes/removed" in capsys.readouterr().out
    _tonight(nights, "vllm", Status.FAIL)
    assert _compare(nights) == 1
    assert "same pin; fixture corpus changed: 1 status change(s)" in capsys.readouterr().out


def test_synthetic_strategies_do_not_count_as_a_change(nights: Path) -> None:
    def stressed(run: RunResults) -> RunResults:
        checks = (
            CheckResult("expected_match", "nonstream", Status.PASS),
            CheckResult("expected_match", "char:1", Status.FAIL),
        )
        case = replace(run.cases[0], status=Status.FAIL, checks=checks)
        return replace(run, run=replace(run.run, synthetic_strategies=("char:1",)), cases=(case, *run.cases[1:]))

    _edit(nights / "tonight" / "vllm.json", stressed)
    assert _compare(nights) == 0


def test_long_lists_are_cut_but_entries_are_complete() -> None:
    ids = [f"qwen3-hermes/f{n:02}" for n in range(25)]
    assert validate_nightly._listed(ids).startswith("25: qwen3-hermes/f00, ")
    assert validate_nightly._listed(ids).endswith("qwen3-hermes/f19 and 5 more")
    info = RunInfo("", "", "test", "3.12", "0" * 64, ("token",), "test")
    old, new = (
        RunResults("t", EngineInfo("vllm", "1"), info, tuple(CaseResult(i, "qwen3-hermes", s) for i in ids))
        for s in (Status.PASS, Status.FAIL)
    )
    lines, _ = validate_nightly.compare_published({"vllm": new}, [old], [])
    (entry,) = [json.loads(ln) for ln in lines if ln.startswith("{")]
    assert entry["fixtures"] == ids


def test_new_and_missing_engines_are_named(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (nights / "published" / "vllm.json").unlink()
    (nights / "tonight" / "mlx_lm.json").unlink()
    assert _compare(nights, "--skip", "mlx_lm") == 0
    out = capsys.readouterr().out
    assert "**vllm** 1.0 (commit aaaaaaaaaaaa): no published results to compare with" in out
    assert "**mlx_lm**: skipped tonight, so its published column goes away" in out
    (nights / "tonight" / "ollama.json").unlink()
    assert _compare(nights, "--skip", "mlx_lm") == 1
    assert "missing report(s): ollama" in capsys.readouterr().err


def test_report_problems_come_before_status_changes(nights: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _tonight(nights, "sglang", Status.FAIL)
    (nights / "tonight" / "vllm.json").write_text("{")
    assert _compare(nights) == 1
    first, second = capsys.readouterr().err.splitlines()
    assert "vllm.json: cannot load report" in first and "sglang: 1 unacknowledged" in second


@pytest.mark.parametrize("damage", ["missing", "empty", "corrupt"])
def test_unusable_published_results_block(nights: Path, capsys: pytest.CaptureFixture[str], damage: str) -> None:
    published = nights / "published"
    if damage == "corrupt":
        (published / "vllm.json").write_text("{}")
    else:
        shutil.rmtree(published)
        if damage == "empty":
            published.mkdir()
    assert _compare(nights) == 1
    assert "cannot check status changes" in capsys.readouterr().err


def test_a_blocked_night_is_withheld_in_the_attempt_record(nights: Path) -> None:
    _tonight(nights, "vllm", Status.FAIL)
    assert _compare(nights, "--attempt-out", str(nights / "attempt.json")) == 1
    assert set(json.loads((nights / "attempt.json").read_text())["engines"].values()) == {"withheld"}


# --------------------------------------------------------------------------- the nightly workflow's site job

NIGHTLY = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8")


def _step(step_id: str) -> str:
    """The text of the site job's step with this id."""
    site = NIGHTLY[NIGHTLY.index("\n  site:\n") : NIGHTLY.index("\n  deploy:\n")]
    (step,) = [s for s in re.split(r"\n(?=      - )", site) if f"\n        id: {step_id}\n" in s]
    return step


def _run_step(step_id: str, cwd: Path, not_compared: str = "", engine_jobs: str = "success") -> tuple[int, str]:
    """Run a step as the runner does, with a stand-in for ``uv run python``; return its exit code and job summary."""
    body = textwrap.dedent(_step(step_id).split("        run: |\n", 1)[1])
    (cwd / "bin").mkdir(exist_ok=True)
    (cwd / "bin" / "uv").write_text(f'#!/bin/sh\nshift 2\nexec "{sys.executable}" "$@"\n')
    (cwd / "bin" / "uv").chmod(0o755)
    if not (cwd / "scripts").exists():
        (cwd / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    env = {
        **os.environ,
        "PATH": f"{cwd / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_STEP_SUMMARY": str(cwd / "summary.md"),
        "ENGINE_JOBS": engine_jobs,
        "NOT_COMPARED": not_compared,
    }
    cmd = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", body]
    code = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=120).returncode
    return code, (cwd / "summary.md").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_workflow_blocks_and_explains_in_the_job_summary(tmp_path: Path) -> None:
    fixtures = load_fixtures([ROOT / "fixtures"])
    for night, status in (("published-results", Status.PASS), ("nightly-results", Status.FAIL)):
        (tmp_path / night).mkdir()
        for engine in ENGINES:
            _write(tmp_path / night, engine, fixtures, status)
    code, summary = _run_step("validate", tmp_path)
    assert code == 1
    assert f"vllm: {len(fixtures) - 1} unacknowledged status change(s)" in summary and '"reason": ""' in summary

    code, summary = _run_step("validate", tmp_path, not_compared="this repository is not redd34/canitoolcall")
    assert code == 0 and "**Status changes are not checked: this repository is not redd34/canitoolcall.**" in summary

    # Good reports are not enough: an engine job fails when one of its engine tests does.
    code, _ = _run_step("validate", tmp_path, not_compared="not compared", engine_jobs="failure")
    assert code == 1

    shutil.rmtree(tmp_path / "published-results")
    code, summary = _run_step("validate", tmp_path)
    assert code == 1 and "cannot check status changes" in summary


def test_workflow_fetches_the_published_results_before_validating() -> None:
    assert NIGHTLY.index(_step("baseline")) < NIGHTLY.index(_step("validate")) < NIGHTLY.index(_step("build"))
    fetch = _step("baseline")
    assert "if: env.NOT_COMPARED == ''" in fetch and "shell: bash" in fetch  # shell: bash sets pipefail
    assert "continue-on-error" not in fetch
    assert "--site https://redd34.github.io/canitoolcall/ --out published-results" in fetch
    assert "github.repository != 'redd34/canitoolcall'" in NIGHTLY
    assert "steps.baseline.outcome == 'failure'" in NIGHTLY


def test_an_engine_job_failure_is_never_ignored() -> None:
    assert "continue-on-error" not in NIGHTLY
    assert "ENGINE_JOBS: ${{ needs.run.result }}" in _step("validate")
