"""Exercise the promotion gate with temporary synthetic reports, never published results."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from canitoolcall.adapters import ENGINES
from canitoolcall.fixtures import fixtures_digest, load_fixtures
from canitoolcall.results import CaseResult, CheckResult, EngineInfo, RunInfo, RunResults, Status

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import validate_nightly

sys.path.pop(0)


@pytest.fixture
def reports(tmp_path: Path, sample_fixtures_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(validate_nightly, "FIXTURES", sample_fixtures_dir)
    (fx,) = load_fixtures([sample_fixtures_dir])
    timestamp = "2026-01-01T00:00:00Z"
    info = RunInfo(timestamp, timestamp, "test", "3.12", fixtures_digest([fx]), ("token",), "test")
    check = CheckResult("expected_match", "nonstream", Status.FAIL)
    failed = CaseResult(fx.id, fx.family, Status.FAIL, checks=(check,))
    unsupported = CaseResult(fx.id, fx.family, Status.UNSUPPORTED, reason="test")
    for engine in ENGINES:
        cases = (unsupported,) if engine == "transformers" else (failed,)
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
        (lambda d: d["cases"].clear(), "missing 1 fixture"),
        (lambda d: d["cases"][0].update(fixture_id="qwen3-hermes/unexpected"), "unexpected fixture"),
        (lambda d: d["cases"][0].update(family="other"), "wrong family"),
        (lambda d: d["run"].update(fixtures_digest="0" * 64), "fixture digest differs"),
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
