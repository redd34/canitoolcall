"""Freshness and nightly attempts (matrix.json 1.4), built from synthetic results files in temporary directories."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from canitoolcall.cli import EXIT_ERROR, EXIT_OK, main
from canitoolcall.lookup import LookupFailure, check_version, format_table, lookup
from canitoolcall.matrix import STALE_AFTER_HOURS, Attempt, load_attempt, render_site
from canitoolcall.results import CaseResult, CheckResult, EngineInfo, RunInfo, RunResults, Status

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import carry_forward

sys.path.pop(0)

SCHEMA = json.loads((Path(__file__).parents[2] / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
TESTED = "2026-12-17T10:00:00Z"
BUILD = datetime(2026, 12, 18, 6, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)  # more than STALE_AFTER_HOURS after TESTED


def _run(engine: str, finished: str = TESTED) -> RunResults:
    case = CaseResult(
        "qwen3-hermes/x", "qwen3-hermes", Status.PASS, (CheckResult("expected_match", "nonstream", Status.PASS),)
    )
    info = RunInfo("2026-12-17T09:00:00Z", finished, "linux-x86_64", "3.12", "0" * 64, ("one",), "soft-v1")
    return RunResults("0.4.0", EngineInfo(engine, "1.0", None), info, (case,))


def _results(tmp_path: Path, *engines: str) -> Path:
    results = tmp_path / "results"
    results.mkdir(parents=True)
    for engine in engines:
        _run(engine).write(results / f"{engine}-1.0.json")
    return results


def _build(results: Path, out: Path, attempt: Attempt | None = None, at: datetime = BUILD) -> dict[str, Any]:
    render_site(results, out, fixtures_dir=results / "no-corpus", attempt=attempt, generated_at=at)
    data = json.loads((out / "matrix.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, SCHEMA)
    return data  # type: ignore[no-any-return]


def test_fresh_engine(tmp_path: Path) -> None:
    attempt = Attempt("2026-12-18T05:00:00Z", {"vllm": "published"}, "https://github.com/o/r/actions/runs/1")
    data = _build(_results(tmp_path, "vllm"), tmp_path / "site", attempt)
    assert data["generated_at"] == "2026-12-18T06:00:00Z"
    assert data["engines"][0]["data"] == "data/vllm-1.0.json"
    assert data["freshness"] == {
        "stale_after_hours": STALE_AFTER_HOURS,
        "attempt_url": "https://github.com/o/r/actions/runs/1",
        "engines": {
            "vllm": {
                "status": "fresh",
                "last_tested_at": TESTED,
                "last_attempted_at": "2026-12-18T05:00:00Z",
                "last_attempt": "published",
            }
        },
    }
    index = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert '<span class="fr fr-fresh">fresh</span>' in index and "Check the dates" not in index
    row = lookup(data, "qwen3-hermes", now=BUILD)["cells"][0]
    assert row["freshness"]["status"] == "fresh"


def test_stale_engine_on_site_and_in_lookup(tmp_path: Path) -> None:
    data = _build(_results(tmp_path, "vllm"), tmp_path / "site", at=LATER)
    assert data["freshness"]["engines"]["vllm"] == {
        "status": "stale",
        "last_tested_at": TESTED,
        "last_attempted_at": None,
        "last_attempt": None,
    }
    index = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert '<span class="fr fr-stale">stale</span>' in index and "Check the dates before citing" in index
    cell = (tmp_path / "site" / "cells/vllm/1.0/qwen3-hermes.html").read_text(encoding="utf-8")
    assert "Stale evidence." in cell

    # A matrix built while fresh is judged again at the reader's clock.
    fresh = _build(_results(tmp_path / "b", "vllm"), tmp_path / "b" / "site")
    result = lookup(fresh, "qwen3-hermes", now=LATER)
    assert result["cells"][0]["freshness"]["status"] == "stale"
    assert result["freshness_checked_at"] == "2026-12-21T06:00:00Z"
    assert "Stale evidence" in format_table(result) and "vllm 2026-12-17" in format_table(result)


def test_lookup_judges_a_row_by_its_own_run(tmp_path: Path) -> None:
    """A newer version that did not replay the family says nothing about the older version's evidence."""
    results = _results(tmp_path, "vllm")
    newer = _run("vllm", "2026-12-21T05:00:00Z")
    case = CaseResult("gemma4/x", "gemma4", Status.PASS)
    newer = replace(newer, engine=EngineInfo("vllm", "1.1", None), cases=(case,))
    newer.write(results / "vllm-1.1.json")
    data = _build(results, tmp_path / "site", at=LATER)

    old = lookup(data, "qwen3-hermes", now=LATER)
    assert old["cells"][0]["run_at"] == old["cells"][0]["freshness"]["last_tested_at"] == TESTED
    assert old["cells"][0]["freshness"]["status"] == "stale"
    assert "vllm 2026-12-17. Check before citing." in format_table(old)
    assert lookup(data, "gemma4", now=LATER)["cells"][0]["freshness"]["status"] == "fresh"


def test_unavailable_and_never_run_engines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    attempt = Attempt("2026-12-18T05:00:00Z", {"vllm": "published", "mlx_lm": "unavailable", "sglang": "failed"})
    data = _build(_results(tmp_path, "vllm"), tmp_path / "site", attempt)
    engines = data["freshness"]["engines"]
    assert engines["mlx_lm"] == {
        "status": "unavailable",
        "last_tested_at": None,
        "last_attempted_at": "2026-12-18T05:00:00Z",
        "last_attempt": "unavailable",
    }
    assert engines["sglang"]["status"] == "unavailable" and engines["sglang"]["last_attempt"] == "failed"
    assert [e["name"] for e in data["engines"]] == ["vllm"]  # no column without evidence
    index = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "mlx-lm: no evidence (latest attempt unavailable)" in index
    assert '<span class="fr fr-unavailable">unavailable</span>' in index

    result = lookup(data, "qwen3-hermes", now=BUILD)
    assert set(result["unavailable_engines"]) == {"mlx_lm", "sglang"}
    assert "sglang: no evidence in this matrix (latest attempt: failed)." in format_table(result)
    path = tmp_path / "site" / "matrix.json"
    assert main(["lookup", "qwen3-hermes", "--engine", "mlx_lm", "--matrix", str(path)]) == EXIT_ERROR
    assert "'mlx_lm' has no evidence in this matrix (latest attempt at 2026-12-18T05:00:00Z: unavailable)" in (
        capsys.readouterr().err
    )


def test_failed_attempt_never_refreshes_evidence(tmp_path: Path) -> None:
    """A good night, then a failed one that republishes the same files with the new attempt."""
    good = tmp_path / "good"
    first = _build(
        _results(tmp_path, "vllm", "sglang"),
        good,
        Attempt("2026-12-17T11:00:00Z", {"vllm": "published", "sglang": "published"}),
    )

    previous = tmp_path / "previous"
    assert carry_forward.carry_forward(str(good), previous) == ["sglang-1.0.json", "vllm-1.0.json"]
    assert (previous / "vllm-1.0.json").read_bytes() == (good / "data" / "vllm-1.0.json").read_bytes()
    failed = Attempt("2026-12-18T05:00:00Z", {"vllm": "failed", "sglang": "withheld"})
    second = _build(previous, tmp_path / "republished", failed)

    for name in ("vllm", "sglang"):
        before, after = first["freshness"]["engines"][name], second["freshness"]["engines"][name]
        assert after["last_tested_at"] == before["last_tested_at"] == TESTED
        assert after["last_attempted_at"] == "2026-12-18T05:00:00Z" > before["last_attempted_at"]
    assert second["freshness"]["engines"]["vllm"]["last_attempt"] == "failed"
    assert second["freshness"]["engines"]["sglang"]["last_attempt"] == "withheld"
    assert [c["run_at"] for c in second["cells"]] == [c["run_at"] for c in first["cells"]]
    cell = (tmp_path / "republished" / "cells/vllm/1.0/qwen3-hermes.html").read_text(encoding="utf-8")
    assert "failed, so the results shown are from the earlier run" in cell
    notes = format_table(lookup(second, "qwen3-hermes", now=BUILD))
    assert "vllm: the latest attempt (2026-12-18) was failed; these results are from the earlier run." in notes


def test_old_matrix_without_freshness(tmp_path: Path) -> None:
    data = _build(_results(tmp_path, "vllm"), tmp_path / "site")
    for key in ("generated_at", "freshness"):
        del data[key]
    del data["engines"][0]["data"]
    data["schema_version"] = "1.3"
    check_version(data)
    result = lookup(data, "qwen3-hermes", now=LATER)
    assert result["generated_at"] is None and result["stale_after_hours"] == STALE_AFTER_HOURS
    assert result["cells"][0]["freshness"] == {
        "status": "stale",
        "last_tested_at": TESTED,
        "last_attempted_at": None,
        "last_attempt": None,
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["lookup", "qwen3-hermes", "--matrix", str(path)]) == EXIT_OK
    # And a 1.3 site cannot be carried forward: it does not name its results files.
    (tmp_path / "site" / "matrix.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"needs schema 1\.4"):
        carry_forward.carry_forward(str(tmp_path / "site"), tmp_path / "previous")
    assert not (tmp_path / "previous").exists()


@pytest.mark.parametrize(
    ("freshness", "message"),
    [
        ({"engines": {}}, "stale_after_hours"),
        ({"stale_after_hours": True, "engines": {}}, "stale_after_hours"),
        ({"stale_after_hours": 72, "engines": []}, "freshness engines"),
        ({"stale_after_hours": 72, "engines": {"vllm": {"last_attempt": "maybe"}}}, "invalid engine freshness"),
        ({"stale_after_hours": 72, "engines": {"vllm": {"last_tested_at": 5}}}, "invalid engine freshness"),
    ],
)
def test_lookup_rejects_malformed_freshness(tmp_path: Path, freshness: object, message: str) -> None:
    data = _build(_results(tmp_path, "vllm"), tmp_path / "site")
    data["freshness"] = freshness
    with pytest.raises(LookupFailure, match=message):
        check_version(data)


def test_carry_forward_refuses_a_different_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site"
    _build(_results(tmp_path, "vllm"), site)
    _run("vllm", "2026-12-17T11:11:11Z").write(site / "data" / "vllm-1.0.json")
    out = tmp_path / "previous"
    assert carry_forward.main(["--site", str(site), "--out", str(out)]) == 1
    assert "is not the run the published matrix lists for vllm 1.0" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"engines": {"vllm": "published"}}, "attempted_at"),
        ({"attempted_at": "yesterday", "engines": {"vllm": "published"}}, "attempted_at"),
        ({"attempted_at": "2026-12-18T05:00:00Z", "engines": {}}, "nonempty"),
        ({"attempted_at": "2026-12-18T05:00:00Z", "engines": {"vllm": "great"}}, "invalid attempt outcome"),
        ({"attempted_at": "2026-12-18T05:00:00Z", "engines": {"../x": "failed"}}, "invalid attempt outcome"),
        ({"attempted_at": "2026-12-18T05:00:00Z", "engines": {"vllm": "failed"}, "url": "javascript:x"}, "url"),
    ],
)
def test_attempt_record_validation(tmp_path: Path, record: object, message: str) -> None:
    path = tmp_path / "attempt.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_attempt(path)


def test_attempt_must_agree_with_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = _results(tmp_path, "vllm")
    attempt = tmp_path / "attempt.json"
    out = ["--out", str(tmp_path / "site"), "--fixtures", str(tmp_path / "none")]
    attempt.write_text(json.dumps({"attempted_at": "2026-12-18T05:00:00Z", "engines": {"sglang": "published"}}))
    assert main(["matrix", "--results", str(results), "--attempts", str(attempt), *out]) == EXIT_ERROR
    assert "sglang was published, but the results have no sglang run" in capsys.readouterr().err
    attempt.write_text(json.dumps({"attempted_at": "2026-12-16T05:00:00Z", "engines": {"vllm": "published"}}))
    assert main(["matrix", "--results", str(results), "--attempts", str(attempt), *out]) == EXIT_ERROR
    assert "newer than the attempt record" in capsys.readouterr().err
    attempt.write_text(json.dumps({"attempted_at": "2026-12-18T05:00:00Z", "engines": {"vllm": "published"}}))
    assert main(["matrix", "--results", str(results), "--attempts", str(attempt), *out]) == EXIT_OK


def test_mcp_lookup_carries_freshness(tmp_path: Path) -> None:
    from canitoolcall.mcp_server import tool_lookup

    _build(_results(tmp_path, "vllm"), tmp_path / "site", at=LATER)
    result = tool_lookup(str(tmp_path / "site" / "matrix.json"), "qwen3-hermes")
    assert result["cells"][0]["freshness"]["last_tested_at"] == TESTED
    assert result["cells"][0]["freshness"]["status"] == "stale"  # judged now, long after TESTED
    assert result["stale_after_hours"] == STALE_AFTER_HOURS
