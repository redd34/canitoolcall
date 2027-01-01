"""Disputed results: labelled on every surface, and in no status, count or rate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import jsonschema
import pytest

from canitoolcall.badges import cell_badge, engine_badge, model_badge
from canitoolcall.disputes import Dispute, load_disputes
from canitoolcall.lookup import LookupFailure, check_version, format_table, load_matrix, lookup
from canitoolcall.matrix import build_matrix, load_results, matrix_json, render_site
from canitoolcall.mcp_server import tool_lookup
from canitoolcall.results import CaseResult, CheckResult, EngineInfo, RunInfo, RunResults, Status

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "results" / "2027-01-01"
MODELS = {
    "fam/call": ("org/A", "org/B"),
    "fam/no-call": ("org/A", "org/B"),
    "fam/other": ("org/C",),
    "fam/timeout": ("org/C",),
}


def _case(name: str, status: Status) -> CaseResult:
    if status is Status.ERROR:
        return CaseResult(f"fam/{name}", "fam", status, harness_error="timeout")
    return CaseResult(f"fam/{name}", "fam", status, (CheckResult("expected_match", "nonstream", status),))


def _dispute(**change: Any) -> Dispute:
    fields = {"engine": "vllm", "engine_versions": ("1",), "fixtures": frozenset({"fam/call"}), "models": frozenset()}
    return Dispute(id="d", reason="Another route.", url="https://example.org/why", **{**fields, **change})


def _cell(*disputes: Dispute) -> tuple[Any, dict[str, Any]]:
    """The one cell of a run where A's call fails and its other case passes, as Cell and matrix.json row."""
    run = RunResults(
        "0",
        EngineInfo("vllm", "1", None, {}),
        RunInfo("2026-12-01T00:00:00Z", "2026-12-01T00:00:00Z", "linux", "3.12", "0" * 64, ("token",), "soft-v1"),
        (
            _case("call", Status.FAIL),
            _case("no-call", Status.PASS),
            _case("other", Status.PASS),
            _case("timeout", Status.ERROR),
        ),
    )
    matrix = build_matrix([run], disputes)
    doc = matrix_json(matrix, fixture_models=MODELS, verified_runs=matrix.engines)
    return matrix.cells[0], doc["cells"][0]


def test_contested_failure_is_left_out_without_making_a_pass() -> None:
    cell, row = _cell(_dispute())
    assert row["counts"] == {"pass": 2, "soft_pass": 0, "fail": 0, "error": 1, "unsupported": 0}
    assert (row["status"], row["pass_rate"]) == ("unsupported", None)
    assert row["checks"]["expected_match"]["fail"] == 0
    assert row["disputed"] == {
        "counts": {"pass": 0, "soft_pass": 0, "fail": 1},
        "headline_withheld": True,
        "reasons": [{"id": "d", "count": 1, "reason": "Another route.", "url": "https://example.org/why"}],
    }
    a = row["models"]["org/A"]
    assert (a["status"], a["pass_rate"], a["evidence"]["direct"]["fail"]) == ("unsupported", None, 0)
    assert "disputed" not in row["models"]["org/C"]

    assert (cell_badge(cell)["message"], cell_badge(cell)["color"]) == ("no verdict · 1 disputed", "lightgrey")
    assert engine_badge("vllm", [cell])["message"] == "no verdict · 1 disputed"
    assert model_badge(row, "org/A")["message"] == "no verdict · 1 disputed"


def test_headline_stays_when_the_disputed_case_does_not_change_it() -> None:
    cell, row = _cell(_dispute(fixtures=frozenset({"fam/no-call"})))
    assert (row["status"], row["counts"]["pass"], row["disputed"]["headline_withheld"]) == ("fail", 1, False)
    assert row["pass_rate"] == pytest.approx(1 / 3)
    assert cell_badge(cell)["message"] == "fail · 1/3 strict pass · 1 disputed"
    assert model_badge(row, "org/A")["message"] == "fail · 1/1 scored · direct · 1 disputed"


def test_model_dispute_touches_only_that_models_shared_cases() -> None:
    _, row = _cell(_dispute(fixtures=frozenset(), models=frozenset({"org/A", "org/B"})))
    assert "disputed" not in row and row["counts"]["fail"] == 1
    assert "disputed" not in row["models"]["org/A"], "A is the reference, so its own evidence stands"
    b = row["models"]["org/B"]
    assert b["disputed"]["counts"] == {"pass": 1, "soft_pass": 0, "fail": 1}
    assert b["evidence"]["basis"] == "unscored"


@pytest.mark.parametrize(
    "dispute",
    [
        _dispute(engine_versions=("2",)),
        _dispute(engine="sglang"),
        _dispute(fixtures=frozenset({"fam/timeout"})),  # a harness error claims nothing about the parser
    ],
    ids=["other version", "other engine", "harness error"],
)
def test_dispute_that_does_not_apply_changes_nothing(dispute: Dispute) -> None:
    assert _cell(dispute)[1] == _cell()[1]


# --------------------------------------------------------------------------- the committed list on a real snapshot


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    render_site(SNAPSHOT, out, site_url="https://redd34.github.io/canitoolcall/")
    return out


def test_only_disputed_cases_leave_the_published_counts(site: Path) -> None:
    doc = json.loads((site / "matrix.json").read_text(encoding="utf-8"))
    jsonschema.validate(doc, json.loads((ROOT / "spec" / "matrix.schema.json").read_text(encoding="utf-8")))
    runs = load_results(SNAPSHOT)
    raw = {(c.engine, c.family): c.counts for c in build_matrix(runs).cells}
    by_reason: dict[str, int] = {}
    for c in doc["cells"]:
        left_out = c.get("disputed", {"counts": {}, "reasons": []})
        assert {k: n + left_out["counts"].get(k, 0) for k, n in c["counts"].items()} == raw[(c["engine"], c["family"])]
        for r in left_out["reasons"]:
            by_reason[r["id"]] = by_reason.get(r["id"], 0) + r["count"]
    versions = {r.engine.name: r.engine.version for r in runs}
    named = {  # some disputes are about an older pin only
        d.id: len(d.fixtures)
        for d in load_disputes()
        if d.fixtures and d.engine in versions and d.applies_to(d.engine, versions[d.engine])
    }
    assert named
    assert {k: by_reason[k] for k in named} == named, "every named fixture in the snapshot has a verdict"


def test_lookup_mcp_and_pages_show_the_label(site: Path) -> None:
    model, source = "deepseek-ai/DeepSeek-V3.1", str(site / "matrix.json")
    result = lookup(load_matrix(source), model, "llamacpp")
    (cell,) = result["cells"]
    assert (cell["status"], cell["pass_rate"], cell["counts"]["pass"]) == ("unsupported", None, 2)
    assert cell["disputed"]["headline_withheld"] and cell["disputed"]["counts"]["fail"] == 10
    assert cell["version_date"] == {"kind": "commit", "date": "2026-09-25"}
    assert parse_qs(urlsplit(cell["report_url"]).query)["status"] == ["disputed"]
    assert tool_lookup(source, model, "llamacpp")["cells"][0]["disputed"] == cell["disputed"]

    (reason,) = cell["disputed"]["reasons"]
    row = next(line for line in format_table(result).splitlines() if line.startswith("llamacpp"))
    assert " disputed " in row and "2026-09-25" in row and "pass=2 disputed=10" in row
    assert reason["reason"] in format_table(result) and reason["url"] in format_table(result)

    page = (site / urlsplit(cell["url"]).path.removeprefix("/canitoolcall/")).read_text(encoding="utf-8")
    family = (site / "cells" / "llamacpp" / "a25c9865" / "deepseek.html").read_text(encoding="utf-8")
    for html in (page, family):
        assert "Disputed results</h2>" in html or "Disputed results</h3>" in html
        assert reason["url"] in html and "committed" in html
    assert f"no verdict for {model}" in page
    assert "status=fail%20%28disputed%29" in family
    index = (site / "index.html").read_text(encoding="utf-8")
    assert "committed <time" in index and "released <time" in index


def test_pages_where_everything_is_disputed_do_not_say_nothing_ran(tmp_path: Path) -> None:
    # No family of this snapshot is disputed as a whole, so this dispute is made up. The results are real.
    (run,) = (r for r in load_results(SNAPSHOT) if r.engine.name == "ollama")
    fixtures = frozenset(c.fixture_id for c in run.cases if c.family == "qwen4")
    dispute = _dispute(engine="ollama", engine_versions=(run.engine.version,), fixtures=fixtures)
    render_site(SNAPSHOT, tmp_path, disputes=[dispute])
    doc = json.loads((tmp_path / "matrix.json").read_text(encoding="utf-8"))
    cell = next(c for c in doc["cells"] if (c["engine"], c["family"]) == ("ollama", "qwen4"))
    assert not any(cell["counts"].values()) and cell["checks"] == {} and cell["stress_failures"] == 0
    assert 'class="cell s-disputed"' in (tmp_path / "index.html").read_text(encoding="utf-8")
    family = (tmp_path / cell["page"]).read_text(encoding="utf-8")
    page = (tmp_path / cell["models"]["Qwen/Qwen4-35B-A3B"]["page"]).read_text(encoding="utf-8")
    assert "every scored fixture is" in family and "no supported fixtures" not in family
    for html in (family, page):
        assert "no undisputed cases" in html and "no cases" not in html
    assert "why its results are disputed" in page and "recorded reasons" not in page


def test_lookup_reads_a_matrix_from_before_disputes(site: Path) -> None:
    doc = json.loads((site / "matrix.json").read_text(encoding="utf-8"))
    doc["schema_version"] = "1.4"
    for e in doc["engines"]:
        e.pop("version_date", None)
    for c in doc["cells"]:
        for r in (c, *c.get("models", {}).values()):
            r.pop("disputed", None)
    result = lookup(doc, "deepseek", "llamacpp")
    assert result["cells"][0]["disputed"] is None and result["cells"][0]["version_date"] is None
    assert "Disputed" not in format_table(result)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"counts": {"fail": 1}, "headline_withheld": True, "reasons": []},
        {"counts": {"fail": 0}, "headline_withheld": True, "reasons": [{}]},
        {
            "counts": {"fail": 1},
            "headline_withheld": False,
            "reasons": [{"id": "d", "count": 1, "reason": "r", "url": "javascript:alert(1)"}],
        },
    ],
)
def test_lookup_rejects_malformed_disputes(site: Path, bad: object) -> None:
    doc = json.loads((site / "matrix.json").read_text(encoding="utf-8"))
    doc["cells"][0]["disputed"] = bad
    with pytest.raises(LookupFailure, match="invalid disputed results"):
        check_version(doc)
