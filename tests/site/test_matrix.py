"""Tests for the static matrix site (``canitoolcall.matrix``).

The results files here are written by :class:`RunResults` inside each test.
They are test inputs for the site builder, not published results.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from canitoolcall.adapters.vllm import VllmAdapter
from canitoolcall.cli import EXIT_ERROR, EXIT_OK, main
from canitoolcall.fixtures import fixtures_digest, load_fixtures
from canitoolcall.lookup import lookup
from canitoolcall.matrix import (
    ALIAS_FIELDS,
    Matrix,
    anchor_for,
    build_matrix,
    case_status,
    cell_path,
    check_stats,
    load_results,
    matrix_json,
    model_path,
    render_site,
    repro_command,
)
from canitoolcall.results import (
    CaseResult,
    CheckResult,
    EngineInfo,
    Observation,
    ParsedToolCall,
    ParseResult,
    RunInfo,
    RunResults,
    Status,
)

SAMPLE_ID = "qwen3-hermes/sample-parallel-reasoning"
GOOD = ParseResult(
    content=None,
    reasoning_content="I should call the tools.",
    tool_calls=(
        ParsedToolCall("get_weather", '{"city": "Zürich", "unit": "c"}'),
        ParsedToolCall("search", '{"query": "café \\"best\\"", "filters": {"tags": ["a", "b"], "max": 3}}'),
    ),
)
LOST_ARGS = ParseResult(
    content=None,
    reasoning_content="I should call the tools.",
    tool_calls=(ParsedToolCall("get_weather", ""), GOOD.tool_calls[1]),
)


def _check(name: str, strategy: str, status: Status, detail: str | None = None) -> CheckResult:
    return CheckResult(name, strategy, status, detail)


def _passing_checks(strategies: tuple[str, ...] = ("nonstream", "one", "token")) -> tuple[CheckResult, ...]:
    return tuple(_check(n, s, Status.PASS) for s in strategies for n in ("expected_match", "arguments_json"))


def _run(
    engine: str = "vllm",
    version: str = "0.30.0",
    finished: str = "2026-09-25T10:00:00Z",
    cases: tuple[CaseResult, ...] = (),
    digest: str = "0" * 64,
    strategies: tuple[str, ...] = ("one", "token"),
) -> RunResults:
    return RunResults(
        canitoolcall_version="0.1.0.dev0",
        engine=EngineInfo(engine, version, "abc123def4567890", {"transformers": "5.17.0"}),
        run=RunInfo("2026-09-25T09:59:00Z", finished, "linux-aarch64", "3.12.13", digest, strategies, "soft-v1"),
        cases=cases,
    )


def _failing_case(fixture_id: str = SAMPLE_ID, family: str = "qwen3-hermes") -> CaseResult:
    checks = (
        *_passing_checks(("nonstream", "one")),
        _check("expected_match", "token", Status.FAIL, "tool_calls[0].arguments differ"),
        _check("arguments_json", "token", Status.FAIL, "tool_calls[0]: '' is not a JSON object"),
        _check("split_invariance", "token", Status.FAIL, "token differs from one"),
    )
    return CaseResult(
        fixture_id,
        family,
        Status.FAIL,
        checks,
        parser_config={"tool_parser": "hermes", "reasoning_parser": "qwen3"},
        skipped_strategies={"special": "adapter does not expose special token ids"},
        observed=Observation(nonstream=GOOD, streams={"one": GOOD, "token": LOST_ARGS}),
    )


def _sample_runs() -> list[RunResults]:
    vllm_cases = (
        _failing_case(),
        CaseResult("qwen3-hermes/other", "qwen3-hermes", Status.PASS, _passing_checks()),
        CaseResult(
            "qwen3-hermes/soft",
            "qwen3-hermes",
            Status.SOFT_PASS,
            (*_passing_checks(), _check("stream_equals_nonstream", "token", Status.SOFT_PASS, "content: '\\n'")),
        ),
        CaseResult("deepseek/v4", "deepseek", Status.UNSUPPORTED, reason="no parser for DeepSeek-V4.1"),
    )
    sglang_cases = (
        CaseResult(SAMPLE_ID, "qwen3-hermes", Status.PASS, _passing_checks()),
        CaseResult("qwen3-hermes/other", "qwen3-hermes", Status.ERROR, harness_error="worker timed out"),
    )
    return [_run(cases=vllm_cases), _run("sglang", "0.5.20", cases=sglang_cases)]


def _write(tmp_path: Path, runs: list[RunResults]) -> Path:
    results = tmp_path / "results"
    for run in runs:
        run.write(results / run.default_filename())
    results.mkdir(exist_ok=True)
    return results


# --------------------------------------------------------------------------- aggregation


def test_build_matrix_cells_and_counts() -> None:
    m = build_matrix(_sample_runs())
    assert m.families == ("deepseek", "qwen3-hermes")
    assert m.engines == (("sglang", "0.5.20"), ("vllm", "0.30.0"))
    cell = m.cell("qwen3-hermes", "vllm", "0.30.0")
    assert cell is not None
    assert cell.status is Status.FAIL
    assert cell.counts == {"pass": 1, "soft_pass": 1, "fail": 1, "error": 0, "unsupported": 0}
    assert cell.pass_rate == pytest.approx(1 / 3)
    assert cell.run_at == "2026-09-25T10:00:00Z"
    weak = {k.check: (k.counts["pass"], k.applied) for k in cell.weak_checks}
    assert weak == {
        "expected_match": (2, 3),
        "arguments_json": (2, 3),
        "split_invariance": (0, 1),
        "stream_equals_nonstream": (0, 1),
    }

    ds = m.cell("deepseek", "vllm", "0.30.0")
    assert ds is not None and ds.status is Status.UNSUPPORTED and ds.pass_rate is None
    assert m.cell("deepseek", "sglang", "0.5.20") is None
    sg = m.cell("qwen3-hermes", "sglang", "0.5.20")
    assert sg is not None and sg.status is Status.ERROR


def test_latest_run_wins_and_versions_sort_naturally() -> None:
    old = _run(version="0.10.0", finished="2026-09-20T00:00:00Z", cases=(_failing_case(),))
    new = _run(
        version="0.10.0",
        finished="2026-09-24T00:00:00+00:00",
        cases=(CaseResult(SAMPLE_ID, "qwen3-hermes", Status.PASS, _passing_checks()),),
    )
    older_version = _run(version="0.9.2", cases=(_failing_case(),))
    m = build_matrix([new, old, older_version])
    assert m.engines == (("vllm", "0.9.2"), ("vllm", "0.10.0"))
    cell = m.cell("qwen3-hermes", "vllm", "0.10.0")
    assert cell is not None and cell.status is Status.PASS
    assert m.run_for("vllm", "0.10.0") is new


def _one_case(finished: str, **kw: Any) -> RunResults:
    """A later run of only one passing fixture, as a case page's replay command makes it."""
    return _run(finished=finished, cases=(CaseResult("qwen3-hermes/other", "qwen3-hermes", Status.PASS),), **kw)


def test_a_narrower_later_run_never_replaces_a_wider_one() -> None:
    full = _sample_runs()[0]
    matrix = build_matrix([full, one := _one_case("2026-09-26T00:00:00Z")])
    cell = matrix.cell("qwen3-hermes", "vllm", "0.30.0")
    assert cell is not None and cell.status is Status.FAIL
    assert matrix.run_for("vllm", "0.30.0") is full and matrix.ignored == (one,)
    # The same fixtures with fewer strategies is narrower too.
    fewer = _run(finished="2026-09-26T00:00:00Z", cases=full.cases, strategies=("one",))
    assert build_matrix([full, fewer]).run_for("vllm", "0.30.0") is full
    # A wider later run replaces an earlier one without a word, as does one of equal coverage.
    early = _one_case("2026-09-24T00:00:00Z")
    assert build_matrix([full, early]).runs == (full,) and build_matrix([full, early]).ignored == ()
    again = _run(finished="2026-09-26T00:00:00Z", cases=full.cases)
    assert build_matrix([again, full]).run_for("vllm", "0.30.0") is again


def test_runs_that_each_cover_something_else_are_refused() -> None:
    other = _run(finished="2026-09-26T00:00:00Z", cases=(CaseResult("gemma4/x", "gemma4", Status.PASS),))
    with pytest.raises(ValueError, match=r"vllm 0\.30\.0 .*2026-09-25T10:00:00Z \(4 cases\).*2026-09-26T00:00:00Z \(1"):
        build_matrix([*_sample_runs(), other])


def test_release_and_development_runs_of_one_version_are_not_merged() -> None:
    import dataclasses

    release = _run(cases=(_failing_case(),))
    dev = dataclasses.replace(release, run=dataclasses.replace(release.run, track="development"))
    release = dataclasses.replace(release, run=dataclasses.replace(release.run, track="release"))
    with pytest.raises(ValueError, match=r"share a version \(vllm 0\.30\.0\)"):
        build_matrix([release, _run(cases=(_failing_case(),)), dev])
    # An unknown track (older reports) conflicts with neither.
    assert build_matrix([_run(cases=(_failing_case(),)), dev]).run_for("vllm", "0.30.0") is not None


def test_stress_strategies_never_count() -> None:
    case = CaseResult(
        SAMPLE_ID,
        "qwen3-hermes",
        Status.FAIL,
        (*_passing_checks(), _check("split_invariance", "char:1", Status.FAIL, "split special token")),
    )
    assert case_status(case) is Status.PASS
    m = build_matrix([_run(cases=(case,), strategies=("one", "token", "char:1"))])
    cell = m.cell("qwen3-hermes", "vllm", "0.30.0")
    assert cell is not None
    assert cell.status is Status.PASS
    assert cell.stress_failures == 1
    assert "split_invariance" not in {k.check for k in cell.checks}


def test_check_stats_take_worst_strategy_per_case() -> None:
    stats = {k.check: k for k in check_stats([_failing_case(), _failing_case()])}
    assert stats["expected_match"].counts["fail"] == 2
    assert stats["expected_match"].applied == 2
    assert stats["expected_match"].pass_rate == 0.0
    assert "parallel_order" not in stats


def test_repro_command_targets_failing_strategies() -> None:
    cmd = repro_command(_failing_case(), "vllm", "fixtures/qwen3-hermes/sample.jsonl")
    assert cmd == (
        "uv run canitoolcall run --engine vllm --fixtures fixtures/qwen3-hermes/sample.jsonl "
        f"--id {_failing_case().fixture_id} --strategy token --observed all --out results/repro"
    )
    only_nonstream = CaseResult("f/x", "f", Status.FAIL, (_check("expected_match", "nonstream", Status.FAIL),))
    assert " --family f --id f/x --strategy one --observed all" in repro_command(only_nonstream, "sglang", None)
    split = CaseResult("f/x", "f", Status.FAIL, (_check("split_invariance", "*", Status.FAIL),))
    assert "--strategy *" not in repro_command(split, "vllm", None)


# --------------------------------------------------------------------------- loading


def test_load_results_roundtrip_and_errors(tmp_path: Path) -> None:
    results = _write(tmp_path, _sample_runs())
    runs = load_results(results)
    assert [r.engine.name for r in runs] == ["sglang", "vllm"]
    assert runs == sorted(_sample_runs(), key=lambda r: r.default_filename())

    (results / "broken.json").write_text('{"schema_version": "0.1"}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json: not a valid results file"):
        load_results(results)
    (results / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_results(results)
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "missing")


# --------------------------------------------------------------------------- rendering


def test_site_names_the_ignored_results_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = _write(tmp_path, _sample_runs())
    _one_case("2026-09-26T00:00:00Z").write(results / "vllm-0.30.0-later.json")
    render_site(results, tmp_path / "site", fixtures_dir=tmp_path / "none")
    data = json.loads((tmp_path / "site" / "matrix.json").read_text(encoding="utf-8"))
    assert {e["name"]: e["data"] for e in data["engines"]}["vllm"] == "data/vllm-0.30.0.json"
    err = capsys.readouterr().err
    assert "ignored vllm-0.30.0-later.json" in err and "vllm-0.30.0.json covers more" in err
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "the latest run that covers every fixture and strategy of the others is shown" in page


def test_site_refuses_two_files_with_one_published_name(tmp_path: Path) -> None:
    results = _write(tmp_path, _sample_runs())
    with gzip.open(results / "vllm-0.30.0.json.gz", "wb") as f:
        f.write((results / "vllm-0.30.0.json").read_bytes())
    with pytest.raises(ValueError, match=r"vllm-0\.30\.0\.json and .*\.json\.gz"):
        render_site(results, tmp_path / "site", fixtures_dir=tmp_path / "none")


def test_site_shows_a_lone_surrogate_as_an_escape(tmp_path: Path) -> None:
    odd = ParseResult(content="\ud83d", tool_calls=(ParsedToolCall("f", '{"q": "\\ud83d"}'),))
    case = _failing_case()
    case = replace(
        case,
        checks=(*case.checks, _check("no_leakage", "one", Status.FAIL, "left over: \ud83d")),
        observed=Observation(nonstream=odd, streams={"one": odd}),
    )
    skipped = CaseResult("gemma4/x", "gemma4", Status.UNSUPPORTED, reason="no parser for \ud83d")
    run = _run(cases=(case, skipped))
    results = _write(tmp_path, [run])
    assert load_results(results) == [run]
    render_site(results, tmp_path / "site", fixtures_dir=tmp_path / "none")
    page = (tmp_path / "site" / "cells/vllm/0.30.0/qwen3-hermes.html").read_text(encoding="utf-8")
    assert "left over: \\ud83d" in page
    cells = json.loads((tmp_path / "site" / "matrix.json").read_bytes())["cells"]
    assert [r["reason"] for c in cells for r in c["unsupported_reasons"]] == ["no parser for \ud83d"]


class _Html(HTMLParser):
    """Collects tags and checks that non-void elements are balanced."""

    VOID = frozenset({"meta", "link", "br", "hr", "img", "input", "wbr", "source", "col", "area", "base"})

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}>, open: {self.stack[-3:]}")
        else:
            self.stack.pop()


def _parse(path: Path) -> _Html:
    p = _Html()
    p.feed(path.read_text(encoding="utf-8"))
    p.close()
    assert not p.errors, p.errors
    assert not p.stack, f"unclosed: {p.stack}"
    return p


def _assert_accessible(page: _Html) -> None:
    tags = [t for t, _ in page.tags]
    html = next(a for t, a in page.tags if t == "html")
    assert html.get("lang") == "en"
    assert tags.count("main") == 1
    assert tags.count("h1") == 1
    assert tags.count("table") == tags.count("caption")
    assert all(a.get("scope") in ("col", "row") for t, a in page.tags if t == "th")


def test_gzipped_results_load_and_publish_as_json(tmp_path: Path) -> None:
    import gzip

    results = _write(tmp_path, _sample_runs())
    plain = results / "vllm-0.30.0.json"
    gz = results / "vllm-0.30.0.json.gz"
    gz.write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    assert sorted(r.engine.name for r in load_results(results)) == ["sglang", "vllm"]
    out = tmp_path / "site"
    html = render_site(results, out).read_text(encoding="utf-8")
    assert 'href="data/vllm-0.30.0.json"' in html
    assert json.loads((out / "data" / "vllm-0.30.0.json").read_text(encoding="utf-8"))["engine"]["name"] == "vllm"
    gz.write_bytes(b"not gzip")
    with pytest.raises(ValueError, match=r"vllm-0\.30\.0\.json\.gz"):
        load_results(results)


def test_render_site(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    results = _write(tmp_path, _sample_runs())
    out = tmp_path / "site"
    index = render_site(results, out, fixtures_dir=sample_fixtures_dir)
    assert index == out / "index.html"

    html = index.read_text(encoding="utf-8")
    _assert_accessible(_parse(index))
    for text in ("vllm", "0.30.0", "sglang", "0.5.20", "2026-09-25", "Qwen3 (Hermes-style JSON)", "2 of 3 cases match"):
        assert text in html
    assert "split_invariance</code> 0/1" in html
    assert 'href="data/vllm-0.30.0.json"' in html
    assert (out / "assets" / "style.css").is_file()
    assert (out / "data" / "vllm-0.30.0.json").read_bytes() == (results / "vllm-0.30.0.json").read_bytes()
    assert (out / ".nojekyll").is_file()
    assert "Built with Llama" in html  # Llama Community License 1.b.i(B)
    # Footer: source repo, issue tracker and CONTRIBUTING (issue #1)
    assert "https://github.com/redd34/canitoolcall" in html
    assert "https://github.com/redd34/canitoolcall/issues/new/choose" in html
    assert "https://github.com/redd34/canitoolcall/blob/main/CONTRIBUTING.md" in html

    data = json.loads((out / "matrix.json").read_text(encoding="utf-8"))
    cells = {(c["family"], c["engine"]): c for c in data["cells"]}
    assert cells[("qwen3-hermes", "vllm")]["status"] == "fail"
    assert cells[("deepseek", "vllm")]["status"] == "unsupported"

    page = out / cell_path("vllm", "0.30.0", "qwen3-hermes")
    assert page.is_file()
    assert cells[("qwen3-hermes", "vllm")]["page"] == "cells/vllm/0.30.0/qwen3-hermes.html"
    parsed = _parse(page)
    _assert_accessible(parsed)
    hrefs = [a.get("href") for t, a in parsed.tags if t == "link"]
    assert hrefs == ["../../../assets/style.css"]
    cell_html = page.read_text(encoding="utf-8")
    assert "https://github.com/redd34/canitoolcall" in cell_html
    assert SAMPLE_ID in cell_html
    repro = f"--fixtures fixtures/qwen3-hermes/sample.jsonl --id {SAMPLE_ID} --strategy token --observed all"
    assert repro in cell_html
    assert "tool_calls[0]: &#39;&#39; is not a JSON object" in cell_html
    assert '<span class="d-add">+' in cell_html  # diff of expected vs the lossy token stream
    assert "&lt;arguments_raw, not valid JSON&gt;" in cell_html
    assert "Matches the expected parse." in cell_html  # nonstream and one agree with the fixture
    assert "&lt;tool_call&gt;" in cell_html  # raw output from the corpus, escaped
    assert "Raw outputs, expected parses and fixture records below come from the current corpus" in cell_html
    assert "hermes" in cell_html and "qwen3" in cell_html  # parser config
    assert "qwen3-hermes/soft" in cell_html
    assert "qwen3-hermes/other" not in cell_html  # strict passes are not listed

    ds = (out / cell_path("vllm", "0.30.0", "deepseek")).read_text(encoding="utf-8")
    assert "no parser for DeepSeek-V4.1" in ds
    sg = (out / cell_path("sglang", "0.5.20", "qwen3-hermes")).read_text(encoding="utf-8")
    assert "worker timed out" in sg
    assert "<code>special</code> skipped for 1 fixture(s): adapter does not expose special token ids" in cell_html


def test_vllm_pages_name_the_frontend(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    out = tmp_path / "site"
    runs = [*_sample_runs(), _run("vllm_rust", cases=(_failing_case(),))]
    render_site(_write(tmp_path, runs), out, fixtures_dir=sample_fixtures_dir)
    # When the pin moves, check again which frontend plain `vllm serve` uses.
    note = f"<code>vllm serve</code> uses in every release up to {VllmAdapter.pinned_version}."
    pages = {p.relative_to(out).as_posix(): note in p.read_text(encoding="utf-8") for p in out.glob("cells/**/*.html")}
    assert note in (out / "index.html").read_text(encoding="utf-8")
    assert {name.split("/")[1] for name in pages} == {"vllm", "vllm_rust", "sglang"}
    assert all(shown == ("/vllm" in name) for name, shown in pages.items()), pages


def test_digest_match_is_reported(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    digest = fixtures_digest(load_fixtures([sample_fixtures_dir]))
    results = _write(tmp_path, [_run(cases=(_failing_case(),), digest=digest)])
    render_site(results, tmp_path / "site", fixtures_dir=sample_fixtures_dir)
    page = (tmp_path / "site" / cell_path("vllm", "0.30.0", "qwen3-hermes")).read_text(encoding="utf-8")
    assert "matches the run" in page


def test_changed_fixture_with_same_id_only_invalidates_affected_run(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    (fixture,) = load_fixtures([sample_fixtures_dir])
    old = replace(fixture, models=("org/Previous",))
    cases = (_failing_case(),)
    runs = [
        _run(cases=cases, digest=fixtures_digest([old])),
        _run("sglang", "0.5.20", cases=cases, digest=fixtures_digest([fixture])),
    ]
    out = tmp_path / "site"
    index = render_site(_write(tmp_path, runs), out, fixtures_dir=sample_fixtures_dir)
    assert index.read_text(encoding="utf-8").count("Unverified fixtures") == 1
    data = json.loads((out / "matrix.json").read_text(encoding="utf-8"))
    cells = {c["engine"]: c for c in data["cells"]}
    assert cells["sglang"]["fixtures_digest_matches"] is True
    assert fixture.reference_model in cells["sglang"]["models"]
    historical = cells["vllm"]
    assert historical["fixtures_digest_matches"] is False
    assert "models" not in historical
    assert historical["counts"] == cells["sglang"]["counts"]
    assert "Family results only" in (out / historical["page"]).read_text(encoding="utf-8")
    answer = lookup(data, fixture.reference_model)
    assert {c["engine"]: c["scope"] for c in answer["cells"]} == {"sglang": "model", "vllm": "family"}


def test_digest_covers_the_run_selection_across_families(tmp_path: Path) -> None:
    fixtures = load_fixtures()
    first = fixtures[0]
    other = next(f for f in fixtures if f.family != first.family)
    cases = (
        CaseResult(first.id, first.family, Status.PASS, _passing_checks()),
        CaseResult(other.id, other.family, Status.UNSUPPORTED, reason="no parser"),
    )
    runs = [
        _run(cases=cases, digest=fixtures_digest([first, other])),
        _run(version="0.29.0", cases=cases, digest=fixtures_digest([first])),
    ]
    out = tmp_path / "site"
    render_site(_write(tmp_path, runs), out)
    cells = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"]
    assert len(cells) == 4
    for cell in cells:
        verified = cell["engine_version"] == "0.30.0"
        assert cell["fixtures_digest_matches"] is verified
        assert ("models" in cell) is verified


def test_historical_snapshot_retains_only_family_results(tmp_path: Path) -> None:
    snapshot = Path(__file__).parents[2] / "results" / "2026-11-15"
    out = tmp_path / "site"
    render_site(snapshot, out)
    cells = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"]
    assert cells and all(not c["fixtures_digest_matches"] and "models" not in c for c in cells)
    shown = sum(sum(c["counts"].values()) + sum(c.get("disputed", {"counts": {}})["counts"].values()) for c in cells)
    assert shown == sum(len(run.cases) for run in load_results(snapshot))


def test_render_without_corpus_and_escapes(tmp_path: Path) -> None:
    evil = CaseResult(
        "qwen3-hermes/x",
        "qwen3-hermes",
        Status.FAIL,
        (_check("no_leakage", "nonstream", Status.FAIL, "<script>alert(1)</script><tool_call> leaked"),),
    )
    results = _write(tmp_path, [_run(version="1.0+cpu/x", cases=(evil,))])
    out = tmp_path / "site"
    render_site(results, out, fixtures_dir=tmp_path / "nowhere")
    page = out / cell_path("vllm", "1.0+cpu/x", "qwen3-hermes")
    assert page.parent.name == "1.0_cpu_x"
    text = page.read_text(encoding="utf-8")
    assert "<script>" not in text
    assert "&lt;tool_call&gt; leaked" in text
    assert "fixture corpus &#39;nowhere&#39; not found" in text
    assert "Family results only" in text
    cell = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"][0]
    assert cell["fixtures_digest_matches"] is False and "models" not in cell
    assert str(tmp_path) not in text  # no absolute local paths in published pages
    assert "does not include the observed parses" in text
    _parse(page)


def test_render_empty_results(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    index = render_site(results, tmp_path / "site")
    text = index.read_text(encoding="utf-8")
    assert "No results yet" in text
    _assert_accessible(_parse(index))


def test_results_schema_rejects_unsafe_fixture_ids(tmp_path: Path) -> None:
    bad = CaseResult("qwen3-hermes/$(touch x)", "qwen3-hermes", Status.FAIL, ())
    results = _write(tmp_path, [_run(cases=(bad,))])
    with pytest.raises(ValueError, match="fixture_id"):
        render_site(results, tmp_path / "site")


def test_cli_matrix_empty_results_dir_hints_at_snapshots(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results"
    _write(results / "x", _sample_runs()).rename(results / "2026-01-01")
    (results / "x").rmdir()
    _sample_runs()[0].write(results / "repro" / "vllm-0.30.0.json")  # a case page's replay, not a snapshot
    assert main(["matrix", "--results", str(results), "--out", str(tmp_path / "o")]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "no results files" in err and "2026-01-01" in err


def test_repro_command_quotes_untrusted_values() -> None:
    case = CaseResult(
        "qwen3-hermes/a", "qwen3-hermes", Status.FAIL, (_check("expected_match", "rand:1:8", Status.FAIL),)
    )
    cmd = repro_command(case, "vllm; rm -rf ~", "fixtures/q h/x.jsonl")
    assert "'vllm; rm -rf ~'" in cmd and "'fixtures/q h/x.jsonl'" in cmd
    # One-token-per-step engines never fall back to the multi-token "one" strategy.
    ok = CaseResult(
        "qwen3-hermes/a", "qwen3-hermes", Status.FAIL, (_check("expected_match", "nonstream", Status.FAIL),)
    )
    assert "--strategy token" in repro_command(ok, "ollama", None, ("one", "special"))


def test_non_http_provenance_url_is_not_a_link(tmp_path: Path) -> None:
    from canitoolcall.matrix import _http_url

    assert _http_url("javascript:alert(document.domain)") is None
    assert _http_url("https://github.com/x") == "https://github.com/x"
    assert _http_url("http:no-host") is None


def test_cli_matrix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = _write(tmp_path, _sample_runs())
    assert main(["matrix", "--results", str(results), "--out", str(tmp_path / "o")]) == EXIT_OK
    assert "index.html" in capsys.readouterr().out


def test_missing_templates(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no site templates"):
        render_site(tmp_path, tmp_path / "o", tmp_path / "no-templates")


def test_matrix_cell_lookup_on_empty() -> None:
    assert Matrix((), (), ()).cell("x", "vllm", "1") is None


def test_run_synthetic_strategies_do_not_count(tmp_path: Path) -> None:
    from dataclasses import replace

    from canitoolcall.matrix import build_cell

    checks = (*_passing_checks(("nonstream", "token")), _check("expected_match", "one", Status.FAIL, "lost"))
    case = CaseResult(SAMPLE_ID, "qwen3-hermes", Status.PASS, checks)
    one_token = _run("ollama", "7af39318", cases=(case,))
    one_token = replace(one_token, run=replace(one_token.run, synthetic_strategies=("one",)))
    cell = build_cell("qwen3-hermes", one_token)
    assert cell.status is Status.PASS and cell.stress_failures == 1
    assert cell.multi_token_synthetic == ("one",)
    assert case_status(case, ("one",)) is Status.PASS
    page = render_site(_write(tmp_path, [one_token]), tmp_path / "site")
    cell_page = (page.parent / cell_path("ollama", "7af39318", "qwen3-hermes")).read_text(encoding="utf-8")
    assert "streams one token per event" in cell_page


# --------------------------------------------------------------------------- matrix.json schema and lookup


def _built_matrix_json(tmp_path: Path, sample_fixtures_dir: Path) -> Path:
    out = tmp_path / "site"
    render_site(_write(tmp_path, _sample_runs()), out, fixtures_dir=sample_fixtures_dir)
    return out / "matrix.json"


def test_matrix_json_validates_against_schema(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    import jsonschema

    schema = json.loads((Path(__file__).parents[2] / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    data = json.loads(_built_matrix_json(tmp_path, sample_fixtures_dir).read_text(encoding="utf-8"))
    jsonschema.validate(data, schema)
    assert data["schema_version"] == "1.6"
    assert "qwen3-hermes" in data["family_info"]


def test_lookup_cli(tmp_path: Path, sample_fixtures_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _built_matrix_json(tmp_path, sample_fixtures_dir)
    assert main(["lookup", "qwen3-hermes", "--matrix", str(path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "vllm 0.30.0" in out and "sglang 0.5.20" in out and "cells/vllm/0.30.0/qwen3-hermes.html" in out

    assert main(["lookup", "QWEN3-HERMES", "--engine", "VLLM", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["family"] == "qwen3-hermes" and [c["engine"] for c in result["cells"]] == ["vllm"]
    assert result["cells"][0]["status"] == "fail"
    assert result["cells"][0]["url"] == (path.parent.resolve() / "cells/vllm/0.30.0/qwen3-hermes.html").as_uri()

    data = json.loads(path.read_text(encoding="utf-8"))
    model = data["family_info"]["qwen3-hermes"]["models"][0]
    assert main(["lookup", model.lower(), "--json", "--matrix", str(path)]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["matched_by"] == "model name"


def test_lookup_errors(tmp_path: Path, sample_fixtures_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _built_matrix_json(tmp_path, sample_fixtures_dir)
    assert main(["lookup", "no-such-family", "--matrix", str(path)]) == EXIT_ERROR
    assert "unknown family or model" in capsys.readouterr().err
    assert main(["lookup", "qwen3-hermes", "--engine", "nope", "--matrix", str(path)]) == EXIT_ERROR
    assert "unknown engine" in capsys.readouterr().err
    assert main(["lookup", "qwen3-hermes", "--matrix", str(tmp_path / "missing.json")]) == EXIT_ERROR
    assert "cannot read" in capsys.readouterr().err

    data = json.loads(path.read_text(encoding="utf-8"))
    for bad in ({**data, "schema_version": "2.0"}, {k: v for k, v in data.items() if k != "schema_version"}):
        bad_path = tmp_path / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        assert main(["lookup", "qwen3-hermes", "--matrix", str(bad_path)]) == EXIT_ERROR
        assert "schema_version" in capsys.readouterr().err
    bad_path.write_text("not json", encoding="utf-8")
    assert main(["lookup", "qwen3-hermes", "--matrix", str(bad_path)]) == EXIT_ERROR


def test_lookup_without_family_info_matches_slug_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "site"
    render_site(_write(tmp_path, _sample_runs()), out, fixtures_dir=tmp_path / "no-corpus")
    path = out / "matrix.json"
    assert "family_info" not in json.loads(path.read_text(encoding="utf-8"))
    assert main(["lookup", "qwen3-hermes", "--matrix", str(path)]) == EXIT_OK
    capsys.readouterr()
    assert main(["lookup", "Qwen/Qwen3-8B", "--matrix", str(path)]) == EXIT_ERROR
    assert "no model list" in capsys.readouterr().err


def test_lookup_unreachable_url_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import urllib.error
    import urllib.request

    def boom(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("no network in tests")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert main(["lookup", "qwen3-hermes", "--matrix", "https://example.invalid/matrix.json"]) == EXIT_ERROR
    assert "cannot read" in capsys.readouterr().err


# --------------------------------------------------------------------------- lookup hardening


def _doc(**cell: object) -> dict[str, object]:
    base_cell = {
        "family": "alpha",
        "engine": "vllm",
        "engine_version": "1.0",
        "status": "pass",
        "counts": {"pass": 1},
        "pass_rate": 1.0,
        "run_at": "2026-01-01T00:00:00Z",
        "page": "cells/vllm/1.0/alpha.html",
    }
    return {
        "schema_version": "1.0",
        "families": ["alpha", "alphabet", "beta"],
        "family_info": {
            "alpha": {"name": "Alpha", "models": ["org/Alpha-7B"]},
            "alphabet": {"name": "Alphabet", "models": ["org/Alphabet-1B"]},
            "beta": {"name": "Beta", "models": ["org/Beta-3B"]},
        },
        "engines": [{"name": "vllm"}],
        "cells": [{**base_cell, **cell}],
    }


def _write_doc(tmp_path: Path, doc: object) -> Path:
    path = tmp_path / "m.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_lookup_neutralises_control_characters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evil = "\x1b]0;pwned\x07\x9b2J"
    doc = _doc(engine="vl" + evil, engine_version="1" + evil, page="cells/" + evil + ".html")
    doc["families"] = ["alpha", evil]
    doc["cells"][0]["family"] = "alpha"  # type: ignore[index]
    doc["engines"] = [{"name": "vl" + evil}]
    path = _write_doc(tmp_path, doc)
    for extra in ([], ["--json"]):
        assert main(["lookup", "alpha", "--matrix", str(path), *extra]) == EXIT_OK
        out = capsys.readouterr().out
        assert not any((ord(ch) < 0x20 and ch != "\n") or 0x7F <= ord(ch) < 0xA0 for ch in out)
        assert "\\x1b" in out
    assert main(["lookup", "zzz-nope", "--matrix", str(path)]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "\x1b" not in err and "\\x1b" in err


def test_lookup_rejects_bad_status_and_pages(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lookup", "alpha", "--matrix", str(_write_doc(tmp_path, _doc(status="great")))]) == EXIT_ERROR
    assert "status" in capsys.readouterr().err
    for page in (
        "https://evil.example/x",
        "//evil.example/x",
        "/abs/x.html",
        "../x.html",
        "cells/../../x",
        "javascript:alert(1)",
    ):
        path = _write_doc(tmp_path, _doc(page=page))
        assert main(["lookup", "alpha", "--matrix", str(path)]) == EXIT_ERROR, page
        assert "outside the site" in capsys.readouterr().err


def test_lookup_rejects_oversized_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from canitoolcall import lookup as lk

    monkeypatch.setattr(lk, "MAX_BYTES", 100)
    path = tmp_path / "big.json"
    path.write_text(" " * 200 + json.dumps(_doc()), encoding="utf-8")
    with pytest.raises(lk.LookupFailure, match="larger than"):
        lk.load_matrix(str(path))


def test_lookup_old_matrix_without_schema_version_explains(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = _doc()
    del doc["schema_version"]
    assert main(["lookup", "alpha", "--matrix", str(_write_doc(tmp_path, doc))]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "canitoolcall < 0.3" in err and "--matrix" in err and "nightly" in err


def test_lookup_resolution(tmp_path: Path) -> None:
    from canitoolcall.lookup import LookupFailure, resolve_family

    doc = _doc()
    assert resolve_family(doc, "alpha") == ("alpha", "family slug")  # exact beats the longer "alphabet"
    assert resolve_family(doc, "ORG/beta-3b") == ("beta", "model name")
    assert resolve_family(doc, "beta-3b") == ("beta", "model name")
    with pytest.raises(LookupFailure, match=r"only part of a model name.*org/Beta-3B; or beta for the whole family"):
        resolve_family(doc, "beta-3")
    with pytest.raises(LookupFailure, match="several families"):
        resolve_family(doc, "alp")
    with pytest.raises(LookupFailure, match="at least 3"):
        resolve_family(doc, "be")
    with pytest.raises(LookupFailure, match="at least 3"):
        resolve_family(doc, "b")


def test_lookup_multi_version_engine_uses_latest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = _doc()
    cells = doc["cells"]
    assert isinstance(cells, list)
    cells.append({**cells[0], "engine_version": "0.10.0", "status": "fail", "page": "cells/vllm/0.10.0/alpha.html"})
    cells.append({**cells[0], "engine_version": "0.9.1", "page": "cells/vllm/0.9.1/alpha.html"})
    path = _write_doc(tmp_path, doc)
    assert main(["lookup", "alpha", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert [(c["engine_version"], c["status"]) for c in result["cells"]] == [("1.0", "pass")]
    cells[0]["engine_version"] = "0.9.0"
    path = _write_doc(tmp_path, doc)
    assert main(["lookup", "alpha", "--json", "--matrix", str(path)]) == EXIT_OK
    assert [c["engine_version"] for c in json.loads(capsys.readouterr().out)["cells"]] == ["0.10.0"]


def test_lookup_over_http_and_page_base(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import functools
    import http.server
    import threading

    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "matrix.json").write_text(json.dumps(_doc()), encoding="utf-8")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / "site"))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/matrix.json"
        assert main(["lookup", "alpha", "--json", "--matrix", url]) == EXIT_OK
        result = json.loads(capsys.readouterr().out)
        assert result["cells"][0]["url"] == url.replace("matrix.json", "cells/vllm/1.0/alpha.html")
    finally:
        server.shutdown()
        server.server_close()


def test_render_site_publishes_matrix_schema(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    out = tmp_path / "site"
    render_site(_write(tmp_path, _sample_runs()), out, fixtures_dir=sample_fixtures_dir)
    published = json.loads((out / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
    assert published["$id"] == "https://redd34.github.io/canitoolcall/spec/matrix.schema.json"


# --------------------------------------------------------------------------- badges


def _read_json(path: Path) -> dict[str, object]:
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return data


def test_badges_written_for_newest_versions(tmp_path: Path) -> None:
    older = _run("vllm", "0.9.0", cases=(CaseResult("a/1", "qwen3-hermes", Status.PASS, _passing_checks()),))
    results = _write(tmp_path, [*_sample_runs(), older])
    out = tmp_path / "site"
    render_site(results, out, fixtures_dir=tmp_path / "none")

    assert _read_json(out / "badges" / "vllm" / "qwen3-hermes.json") == {
        "schemaVersion": 1,
        "label": "qwen3-hermes on vllm",
        "message": "fail · 1/3 strict pass",
        "color": "red",
    }
    matrix = _read_json(out / "matrix.json")
    cells: list[dict[str, object]] = matrix["cells"]  # type: ignore[assignment]
    row = next(
        c for c in cells if c["engine"] == "vllm" and c["engine_version"] == "0.30.0" and c["family"] == "qwen3-hermes"
    )
    assert row["pass_rate"] == pytest.approx(1 / 3)  # same data as matrix.json

    unsupported = _read_json(out / "badges" / "vllm" / "deepseek.json")
    assert unsupported["message"] == "unsupported"
    assert unsupported["color"] == "lightgrey"

    assert _read_json(out / "badges" / "vllm.json") == {
        "schemaVersion": 1,
        "label": "vllm",
        "message": "0/1 families pass",
        "color": "red",
    }
    sg = _read_json(out / "badges" / "sglang.json")
    assert (sg["message"], sg["color"]) == ("0/1 families pass", "orange")  # an error cell
    assert _read_json(out / "badges" / "sglang" / "qwen3-hermes.json")["message"] == "error · 1/2 strict pass"

    # Stale badge files from an earlier build are removed.
    stale = out / "badges" / "gone.json"
    stale.write_text("{}", encoding="utf-8")
    render_site(results, out, fixtures_dir=tmp_path / "none")
    assert not stale.exists()

    # Only the newest version of each engine gets badges, and cell pages show them only there.
    assert sorted(p.name for p in (out / "badges").glob("*.json")) == ["sglang.json", "vllm.json"]
    new_page = (out / "cells" / "vllm" / "0.30.0" / "qwen3-hermes.html").read_text(encoding="utf-8")
    old_page = (out / "cells" / "vllm" / "0.9.0" / "qwen3-hermes.html").read_text(encoding="utf-8")
    assert "https%3A%2F%2Fredd34.github.io%2Fcanitoolcall%2Fbadges%2Fvllm%2Fqwen3-hermes.json" in new_page
    assert "Badges" in new_page
    assert "Badges" not in old_page


def test_badges_pick_newest_version_by_run_at(tmp_path: Path) -> None:
    from canitoolcall.badges import newest_versions

    cases = (CaseResult("a/1", "qwen3-hermes", Status.PASS, _passing_checks()),)
    older = _run("llamacpp", "ffff123", finished="2026-01-01T00:00:00Z", cases=cases)
    newer = _run("llamacpp", "0abc999", finished="2026-02-01T00:00:00Z", cases=cases)
    assert newest_versions(build_matrix([older, newer])) == {"llamacpp": "0abc999"}
    out = tmp_path / "site"
    render_site(_write(tmp_path, [older, newer]), out, fixtures_dir=tmp_path / "none")
    assert "Badges" in (out / cell_path("llamacpp", "0abc999", "qwen3-hermes")).read_text(encoding="utf-8")
    assert "Badges" not in (out / cell_path("llamacpp", "ffff123", "qwen3-hermes")).read_text(encoding="utf-8")


def test_badge_messages_and_colors() -> None:
    from canitoolcall.badges import badge_markdown, cell_badge, engine_badge
    from canitoolcall.matrix import Cell

    def mk(status: Status, passes: int, total: int) -> Cell:
        counts = {s.value: 0 for s in Status}
        counts["pass"] = passes
        counts[Status.FAIL.value] = total - passes
        return Cell("fam", "eng", "1", counts, status, "2026-01-01T00:00:00Z")

    ok = cell_badge(mk(Status.PASS, 54, 54))
    assert (ok["message"], ok["color"]) == ("pass · 54/54 strict pass", "brightgreen")
    assert cell_badge(mk(Status.FAIL, 23, 54))["message"] == "fail · 23/54 strict pass"
    soft = cell_badge(mk(Status.SOFT_PASS, 0, 3))
    assert (soft["message"], soft["color"]) == ("soft pass · 0/3 strict pass", "yellowgreen")
    err = cell_badge(mk(Status.ERROR, 1, 4))
    assert (err["message"], err["color"]) == ("error · 1/4 strict pass", "orange")
    none = Cell("fam", "eng", "1", {s.value: 0 for s in Status}, Status.UNSUPPORTED, "")
    assert cell_badge(none)["message"] == "unsupported"
    assert engine_badge("eng", [none])["message"] == "unsupported"
    assert badge_markdown("badges/x.json", "x", "https://example.org/site").endswith(
        "?url=https%3A%2F%2Fexample.org%2Fsite%2Fbadges%2Fx.json)"
    )


def test_model_badges_show_coverage_and_basis() -> None:
    from canitoolcall.badges import model_badge, model_badge_files, model_badge_path

    cases = (
        CaseResult("fam/direct", "fam", Status.SOFT_PASS),
        CaseResult("fam/shared", "fam", Status.FAIL),
        CaseResult("fam/error", "fam", Status.ERROR, harness_error="timeout"),
        CaseResult("fam/skip", "fam", Status.UNSUPPORTED, reason="no parser"),
        CaseResult("fam/pass", "fam", Status.PASS),
    )
    models = {
        "fam/direct": ("org/B", "org/C"),
        "fam/shared": ("org/A", "org/B"),
        "fam/error": ("org/C", "org/D"),
        "fam/skip": ("org/B", "org/C", "org/D"),
        "fam/pass": ("org/E", "org/F"),
    }
    matrix = build_matrix([_run(cases=cases)])
    info = {"fam": {"name": "Fam", "models": ["org/A", "org/G"]}}
    doc = matrix_json(matrix, info, fixture_models=models, verified_runs=matrix.engines)
    cell = doc["cells"][0]
    got = {m: (b["message"], b["color"]) for m in "ABCDEFG" for b in [model_badge(cell, f"org/{m}")]}
    assert got == {
        "A": ("fail · 1/1 scored · direct", "red"),
        "B": ("fail · 2/3 scored · mixed", "red"),
        "C": ("error · 1/3 scored · shared", "orange"),
        "D": ("error · 0/2 scored", "orange"),  # unscored: no basis, never green
        "E": ("pass · 1/1 scored · direct", "brightgreen"),
        "F": ("pass · 1/1 scored · shared", "blue"),  # a shared-only pass is not shown as a model pass
        "G": ("no model result", "lightgrey"),
    }
    assert model_badge(cell, "org/E")["label"] == "E on vllm"
    files = model_badge_files(matrix, doc)
    assert files[model_badge_path("vllm", "fam", "org/F")][1] == cell["models"]["org/F"]["page"]
    assert files[model_badge_path("vllm", "fam", "org/G")][1] == cell["page"]
    assert len(files) == 7

    skipped = build_matrix([_run(cases=(CaseResult("fam/skip", "fam", Status.UNSUPPORTED, reason="no parser"),))])
    doc = matrix_json(skipped, fixture_models=models, verified_runs=skipped.engines)
    assert model_badge(doc["cells"][0], "org/B")["message"] == "unsupported · 0/1 scored"

    # Unverified fixtures withdraw every model row; badges stay grey and link to the family page.
    doc = matrix_json(matrix, info, fixture_models=models)
    cell = doc["cells"][0]
    assert {model_badge(cell, f"org/{m}")["message"] for m in "AG"} == {"unverified"}
    assert {page for _, page in model_badge_files(matrix, doc).values()} == {cell["page"]}


def test_model_badges_written_with_stable_links(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    from canitoolcall.badges import model_badge_path, model_link_path

    (fixture,) = load_fixtures([sample_fixtures_dir])
    model = fixture.reference_model
    run = _run(cases=(_failing_case(),), digest=fixtures_digest([fixture]))
    older = _run(
        version="0.9.0", finished="2026-01-01T00:00:00Z", cases=(_failing_case(),), digest=run.run.fixtures_digest
    )
    out = tmp_path / "site"
    results = _write(tmp_path, [run, older])
    render_site(results, out, fixtures_dir=sample_fixtures_dir, site_url="https://example.org/p/")
    cell_badge = (out / "badges" / "vllm" / "qwen3-hermes.json").read_text(encoding="utf-8")
    badge = _read_json(out / model_badge_path("vllm", "qwen3-hermes", model))
    assert badge == {
        "schemaVersion": 1,
        "label": f"{model.rpartition('/')[2]} on vllm",
        "message": "fail · 1/1 scored · direct",
        "color": "red",
    }
    link = (out / model_link_path("vllm", "qwen3-hermes", model)).read_text(encoding="utf-8")
    page = model_path("vllm", "0.30.0", "qwen3-hermes", model)
    assert f'url=../../../{page}"' in link and (out / page).is_file()
    html = (out / page).read_text(encoding="utf-8")
    assert f"(https://example.org/p/{model_link_path('vllm', 'qwen3-hermes', model)})</code>" in html
    assert "Badge</h2>" not in (out / model_path("vllm", "0.9.0", "qwen3-hermes", model)).read_text(encoding="utf-8")
    assert "badges/" not in (out / "sitemap.xml").read_text(encoding="utf-8")

    # A rebuild with a mismatched corpus keeps the URL but stops claiming a model result.
    mismatched = replace(run, run=replace(run.run, fixtures_digest="1" * 64))
    mismatched.write(results / run.default_filename())
    render_site(results, out, fixtures_dir=sample_fixtures_dir, site_url="https://example.org/p/")
    assert (out / "badges" / "vllm" / "qwen3-hermes.json").read_text(encoding="utf-8") == cell_badge
    unverified = _read_json(out / model_badge_path("vllm", "qwen3-hermes", model))
    assert (unverified["message"], unverified["color"]) == ("unverified", "lightgrey")
    link = (out / model_link_path("vllm", "qwen3-hermes", model)).read_text(encoding="utf-8")
    assert f'url=../../../{cell_path("vllm", "0.30.0", "qwen3-hermes")}"' in link
    assert not (out / page).exists()


def test_lookup_failure_messages_are_sanitised() -> None:
    from canitoolcall.lookup import LookupFailure, lookup

    assert "\x1b" not in str(LookupFailure("bad \x1b[31mred\x1b[0m ‮"))
    assert str(LookupFailure("a\x1bb")) == "a\\x1bb"
    hostile = {
        "schema_version": "1.0",
        "families": ["evil\x1b]0;pwned\x07"],
        "engines": [{"name": "vllm", "version": "0.30.0"}],
        "cells": [],
    }
    with pytest.raises(LookupFailure) as info:
        lookup(hostile, "evil\x1b]0;pwned\x07", engine="vllm")
    assert "\x1b" not in str(info.value) and "\x07" not in str(info.value)


# --------------------------------------------------------------------------- per-model results and newest version


def test_matrix_json_has_per_model_counts_from_fixture_models() -> None:
    import jsonschema

    cases = (
        CaseResult("fam/a", "fam", Status.PASS, _passing_checks()),
        CaseResult("fam/b", "fam", Status.UNSUPPORTED, reason="no parser"),
        CaseResult("fam/c", "fam", Status.UNSUPPORTED, reason="no parser"),
        CaseResult("other/x", "other", Status.PASS, _passing_checks()),
    )
    fixture_models = {"fam/a": ("org/A", "org/A2"), "fam/b": ("org/B",), "fam/c": ("org/B",)}
    matrix = build_matrix([_run(cases=cases)])
    assert all("models" not in c for c in matrix_json(matrix, fixture_models=fixture_models)["cells"])
    data = matrix_json(matrix, fixture_models=fixture_models, verified_runs=matrix.engines)
    schema = json.loads((Path(__file__).parents[2] / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, schema)
    fam = next(c for c in data["cells"] if c["family"] == "fam")
    assert fam["status"] == "pass"
    empty = {"pass": 0, "soft_pass": 0, "fail": 0, "error": 0, "unsupported": 0}
    passed = {**empty, "pass": 1}
    skipped = {**empty, "unsupported": 2}
    alias = dict.fromkeys(ALIAS_FIELDS, "0" * 64) | {"repo": "org/A3", "model": "org/A", "basis": "same_template"}
    alias |= {"revision": "1" * 40, "model_revision": "2" * 40}
    with_alias = matrix_json(matrix, aliases=[alias])
    jsonschema.validate(with_alias, schema)
    assert with_alias["aliases"] == [alias] and "aliases" not in data
    for model, basis in (("org/A", "direct"), ("org/A2", "shared")):
        assert fam["models"][model] == {
            "page": model_path("vllm", "0.30.0", "fam", model),
            "status": "pass",
            "counts": passed,
            "pass_rate": 1.0,
            "unsupported_reasons": [],
            "failing_fixtures": [],
            "findings": [],
            "evidence": {
                "basis": basis,
                "reference_models": ["org/A"],
                "direct": passed if basis == "direct" else empty,
                "shared": passed if basis == "shared" else empty,
            },
        }
    assert fam["models"]["org/B"] == {
        "page": model_path("vllm", "0.30.0", "fam", "org/B"),
        "status": "unsupported",
        "counts": skipped,
        "pass_rate": None,
        # A reason without a recorded code that is not a known legacy message stays unknown.
        "unsupported_reasons": [{"code": "unknown", "reason": "no parser", "count": 2}],
        "failing_fixtures": [],
        "findings": [],
        "evidence": {"basis": "unscored", "reference_models": ["org/B"], "direct": skipped, "shared": empty},
    }
    assert fam["unsupported_reasons"] == fam["models"]["org/B"]["unsupported_reasons"]
    # Older documents remain valid without unsupported reasons, a model page, digest flag or evidence.
    data["schema_version"] = "1.3"
    for c in data["cells"]:
        del c["unsupported_reasons"]
        for row in c.get("models", {}).values():
            del row["unsupported_reasons"]
    jsonschema.validate(data, schema)
    data["schema_version"] = "1.2"
    for row in fam["models"].values():
        del row["page"]
    jsonschema.validate(data, schema)
    data["schema_version"] = "1.1"
    for cell in data["cells"]:
        del cell["fixtures_digest_matches"]
    jsonschema.validate(data, schema)
    data["schema_version"] = "1.0"
    for row in fam["models"].values():
        del row["evidence"]
    jsonschema.validate(data, schema)
    # a case whose fixture is not in the corpus: no per-model data rather than partial counts
    other = next(c for c in data["cells"] if c["family"] == "other")
    assert "models" not in other


def test_model_evidence_separates_scored_cases_from_errors_and_unsupported() -> None:
    cases = (
        CaseResult("fam/direct", "fam", Status.SOFT_PASS),
        CaseResult("fam/shared", "fam", Status.FAIL),
        CaseResult("fam/error", "fam", Status.ERROR, harness_error="timeout"),
        CaseResult("fam/skip", "fam", Status.UNSUPPORTED, reason="no parser"),
    )
    models = {
        "fam/direct": ("org/B", "org/C"),
        "fam/shared": ("org/A", "org/B"),
        "fam/error": ("org/C", "org/D"),
        "fam/skip": ("org/B", "org/C", "org/D"),
    }
    matrix = build_matrix([_run(cases=cases)])
    cell = matrix_json(matrix, fixture_models=models, verified_runs=matrix.engines)["cells"][0]
    rows = cell["models"]
    assert rows["org/A"]["failing_fixtures"] == rows["org/B"]["failing_fixtures"] == ["fam/shared"]
    assert rows["org/C"]["failing_fixtures"] == []  # a soft pass, a harness error and a skip are not failures
    mixed = rows["org/B"]["evidence"]
    assert mixed["basis"] == "mixed"
    assert mixed["reference_models"] == ["org/A", "org/B"]
    assert mixed["direct"]["soft_pass"] == mixed["direct"]["unsupported"] == mixed["shared"]["fail"] == 1
    assert rows["org/B"]["status"] == "fail"
    # A direct harness error cannot turn shared evidence into mixed evidence.
    assert rows["org/C"]["evidence"]["basis"] == "shared"
    assert rows["org/C"]["evidence"]["direct"]["error"] == 1
    assert rows["org/D"]["evidence"]["basis"] == "unscored"
    assert rows["org/D"]["status"] == "error" and rows["org/D"]["pass_rate"] == 0.0
    for row in rows.values():
        evidence = row["evidence"]
        for status, count in row["counts"].items():
            assert evidence["direct"][status] + evidence["shared"][status] == count


def test_model_evidence_requires_complete_fixture_metadata() -> None:
    matrix = build_matrix(
        [_run(cases=(CaseResult("fam/a", "fam", Status.PASS), CaseResult("fam/b", "fam", Status.FAIL)))]
    )
    for models in (None, {"fam/a": ("org/A",)}, {"fam/a": ("org/A",), "fam/b": ()}):
        cell = matrix_json(matrix, fixture_models=models, verified_runs=matrix.engines)["cells"][0]
        assert "models" not in cell
        assert cell["status"] == "fail" and cell["pass_rate"] == 0.5


def test_render_site_writes_per_model_counts(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    out = tmp_path / "site"
    digest = fixtures_digest(load_fixtures([sample_fixtures_dir]))
    run = _run(cases=(CaseResult(SAMPLE_ID, "qwen3-hermes", Status.PASS, _passing_checks()),), digest=digest)
    render_site(_write(tmp_path, [run]), out, fixtures_dir=sample_fixtures_dir)
    cell = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"][0]
    row = cell["models"]["Qwen/Qwen3-0.6B"]
    assert row["counts"]["pass"] == row["evidence"]["direct"]["pass"] == 1


def _finder(html: str) -> dict:
    return json.loads(html.split('id="finder-data">', 1)[1].split("</script>", 1)[0])


def test_finder_only_indexes_verified_evidence(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    (fixture,) = load_fixtures([sample_fixtures_dir])
    run = _run(cases=(_failing_case(),), digest=fixtures_digest([fixture]))
    other = _run(engine="sglang", cases=(_failing_case(),))  # mismatched corpus
    out = tmp_path / "site"
    runs = _write(tmp_path, [run, other])
    index = render_site(runs, out, fixtures_dir=sample_fixtures_dir)
    html = index.read_text(encoding="utf-8")
    _assert_accessible(_parse(index))
    assert (out / "assets" / "finder.js").is_file()
    assert "<label>Model repository" in html and "<label>Engine and pin" in html and "<label>Scenario" in html
    assert 'id="grid-h"' in html and 'class="directory"' in html
    (entry,) = _finder(html)[fixture.reference_model]
    assert (entry["engine"], entry["pin"], entry["date"]) == ("vllm", "0.30.0", "2026-09-25")
    assert (
        entry["scenarios"]["Parallel calls with reasoning"]
        == entry["scenarios"][""]
        == {
            "basis": "direct",
            "counts": {"fail": 1},
            "example": {"id": SAMPLE_ID, "status": "fail", "anchor": anchor_for(SAMPLE_ID)},
        }
    )
    assert (out / entry["page"]).is_file()
    assert f'href="{entry["page"]}"' in html  # also navigable without JS
    assert f'id="{anchor_for(SAMPLE_ID)}"' in (out / entry["cell"]).read_text(encoding="utf-8")

    # A rebuild without a corpus must withdraw stale shortcuts and retain the family matrix.
    html = render_site(runs, out, fixtures_dir=tmp_path / "absent").read_text(encoding="utf-8")
    assert 'id="finder-data"' not in html and "finder.js" not in html
    assert 'id="grid-h"' in html and "no verified model pages" in html


def test_finder_ignores_synthetic_failures(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    (fixture,) = load_fixtures([sample_fixtures_dir])
    run = _run(cases=(_failing_case(),), digest=fixtures_digest([fixture]))
    run = replace(run, run=replace(run.run, synthetic_strategies=("token",)))
    html = render_site(_write(tmp_path, [run]), tmp_path / "site", fixtures_dir=sample_fixtures_dir).read_text(
        encoding="utf-8"
    )
    entry = _finder(html)[fixture.reference_model][0]
    for scenario in entry["scenarios"].values():
        assert scenario == {"counts": {"pass": 1}, "basis": "direct"}


def test_model_destinations_follow_fixture_membership(tmp_path: Path) -> None:
    # A passing family includes a supported V3.1 entry and unsupported V3.2 entries.
    shared = "deepseek/vllm-v31-text-before-call"
    skipped = ("deepseek/v32-single-call", "deepseek/sglang-v32-text-before-empty-invoke")
    selected = [f for f in load_fixtures() if f.id in (shared, *skipped)]
    assert len(selected) == 3
    family = "deepseek"
    reason = "Missing <parser> at this pin"
    cases = (
        CaseResult(shared, family, Status.PASS, _passing_checks()),
        *(CaseResult(i, family, Status.UNSUPPORTED, reason=reason) for i in skipped),
    )
    run = _run("ollama", "test-pin", cases=cases, digest=fixtures_digest(selected))
    out = tmp_path / "site"
    base = "https://example.org/project/"
    render_site(_write(tmp_path, [run]), out, site_url=base)
    cell = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"][0]
    assert cell["status"] == "pass"
    family_page = out / cell["page"]
    parsed = _parse(family_page)
    tags = {attrs["id"] for _, attrs in parsed.tags if "id" in attrs}
    family_links = {attrs["href"] for tag, attrs in parsed.tags if tag == "a"}
    sitemap = (out / "sitemap.xml").read_text(encoding="utf-8")
    finder = _finder((out / "index.html").read_text(encoding="utf-8"))
    for model, row in cell["models"].items():
        (entry,) = finder[model]
        result = entry["scenarios"][""]
        assert result["basis"] == row["evidence"]["basis"]
        assert result["counts"] == {k: n for k, n in row["counts"].items() if n}
        assert entry["page"] == row["page"]
        page = out / row["page"]
        assert "../../../" + row["page"] in family_links
        assert (f"<loc>{base}{row['page']}</loc>" in sitemap) == (row["status"] != "unsupported")
        rendered = _parse(page)
        _assert_accessible(rendered)
        html = page.read_text(encoding="utf-8")
        assert f'<link rel="canonical" href="{base}{row["page"]}">' in html
        assert f"<h1>{model} " in html and "Ollama test-pin" in html and run.run.finished_at in html
        targets = {href for tag, attrs in rendered.tags if tag == "a" and (href := attrs["href"]) and "#f-" in href}
        expected = {anchor_for(f.id) for f in selected if model in f.models}
        assert targets == {"../../../../" + cell["page"] + "#" + anchor for anchor in expected}
        assert expected <= tags
        if model == "deepseek-ai/DeepSeek-V3.2":
            assert row["status"] == "unsupported"
            assert "Unscored." in html and "2 unsupported" in html and "cases match" not in html
            assert html.count("Missing &lt;parser&gt; at this pin") == 1
        elif model == "deepseek-ai/DeepSeek-V3.1-Terminus":
            assert "Shared format only." in html and "1 of 1 ordinary cases match" in html
        else:
            assert "Direct evidence." in html


def test_model_page_diagnoses_failure_and_retires_stale_links(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    (fixture,) = load_fixtures([sample_fixtures_dir])
    run = _run(cases=(_failing_case(),), digest=fixtures_digest([fixture]))
    out = tmp_path / "site"
    results = _write(tmp_path, [run])
    render_site(results, out, fixtures_dir=sample_fixtures_dir)
    page = out / model_path(run.engine.name, run.engine.version, fixture.family, fixture.reference_model)
    html = page.read_text(encoding="utf-8")
    assert "expected_match" in html and "tool_calls[0].arguments differ" in html
    assert "Scenarios and replay modes" in html and html.count("Parallel calls with reasoning") == 1
    assert 'rel="canonical"' not in html
    # A later build with unverifiable metadata must withdraw the previously valid page.
    user_page = page.with_name("personal-abcdef012345.html")
    user_page.write_text("Unrelated file", encoding="utf-8")
    render_site(results, out, fixtures_dir=tmp_path / "absent")
    assert not page.exists()
    assert user_page.read_text(encoding="utf-8") == "Unrelated file"


def test_model_paths_distinguish_sanitized_or_case_folded_ids() -> None:
    models = ["a/B_c", "a_B/c", "a/b_c"]
    paths = {model_path("eng", "pin", "family", m).casefold() for m in models}
    assert len(paths) == len(models)
    assert ".." not in Path(model_path("eng", "pin", "family", "../escaped")).parts


def _doc_with_models() -> dict[str, object]:
    doc = _doc(counts={"pass": 2, "unsupported": 1})
    doc["family_info"]["alpha"]["models"] = ["org/Alpha-7B", "org/Alpha-70B"]  # type: ignore[index]
    doc["cells"][0]["models"] = {  # type: ignore[index]
        "org/Alpha-7B": {"status": "unsupported", "counts": {"unsupported": 1}, "pass_rate": None},
        "org/Alpha-70B": {"status": "pass", "counts": {"pass": 2}, "pass_rate": 1.0},
    }
    return doc


def test_lookup_by_model_reports_that_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_doc(tmp_path, _doc_with_models())
    assert main(["lookup", "org/Alpha-7B", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "org/Alpha-7B"
    cell = result["cells"][0]
    assert (cell["scope"], cell["status"], cell["pass_rate"], cell["counts"]) == (
        "model",
        "unsupported",
        None,
        {"unsupported": 1},
    )
    assert main(["lookup", "alpha-7b", "--matrix", str(path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "org/Alpha-7B" in out and "unsupported" in out and "whole family" not in out

    assert main(["lookup", "alpha", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["model"] is None and result["cells"][0]["scope"] == "family"
    assert result["cells"][0]["status"] == "pass"


def test_lookup_by_model_without_per_model_data_says_whole_family(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_doc(tmp_path, _doc())
    assert main(["lookup", "org/Alpha-7B", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "org/Alpha-7B"
    assert (result["cells"][0]["scope"], result["cells"][0]["status"]) == ("family", "pass")
    assert main(["lookup", "org/Alpha-7B", "--matrix", str(path)]) == EXIT_OK
    assert "covers the whole family" in capsys.readouterr().out


def test_lookup_rejects_malformed_per_model_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = _doc_with_models()
    doc["cells"][0]["models"]["org/Alpha-7B"]["status"] = "great"  # type: ignore[index]
    assert main(["lookup", "alpha", "--matrix", str(_write_doc(tmp_path, doc))]) == EXIT_ERROR
    assert "status" in capsys.readouterr().err


def test_newest_cell_uses_run_at_not_version_strings() -> None:
    from canitoolcall.lookup import newest_cell

    older = {"engine_version": "ffff123", "run_at": "2026-01-01T00:00:00Z"}
    newer = {"engine_version": "0abc999", "run_at": "2026-02-01T00:00:00+00:00"}
    assert newest_cell([older, newer]) is newer
    assert newest_cell([newer, older]) is newer
    tie_a = {"engine_version": "aaa", "run_at": "2026-02-01T00:00:00Z"}
    tie_b = {"engine_version": "bbb", "run_at": "2026-02-01T00:00:00Z"}
    assert newest_cell([tie_a, tie_b]) is newest_cell([tie_b, tie_a]) is tie_b


def test_lookup_picks_newest_hash_version_by_run_at(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = _doc(engine_version="ffff123", run_at="2026-01-01T00:00:00Z", status="fail")
    cells = doc["cells"]
    assert isinstance(cells, list)
    cells.append({**cells[0], "engine_version": "0abc999", "run_at": "2026-02-01T00:00:00Z", "status": "pass"})
    assert main(["lookup", "alpha", "--json", "--matrix", str(_write_doc(tmp_path, doc))]) == EXIT_OK
    assert [c["engine_version"] for c in json.loads(capsys.readouterr().out)["cells"]] == ["0abc999"]


def test_lookup_rejects_null_run_at(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lookup", "alpha", "--matrix", str(_write_doc(tmp_path, _doc(run_at=None)))]) == EXIT_ERROR
    assert "run_at" in capsys.readouterr().err


def test_lookup_bad_url_and_incomplete_read_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import http.client
    import urllib.request

    assert main(["lookup", "alpha", "--matrix", "http://[::1"]) == EXIT_ERROR
    assert "cannot read" in capsys.readouterr().err

    class Resp:
        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def read(self, n: int) -> bytes:
            raise http.client.IncompleteRead(b"{", 10)

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp())
    assert main(["lookup", "alpha", "--matrix", "https://example.invalid/matrix.json"]) == EXIT_ERROR
    assert "cannot read" in capsys.readouterr().err


def test_lookup_page_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import io
    import urllib.request

    body = json.dumps(_doc()).encode()

    class Resp(io.BytesIO):
        def __enter__(self) -> Resp:
            return self

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp(body))
    assert main(["lookup", "alpha", "--json", "--matrix", "HTTPS://Example.org/m/matrix.json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["cells"][0]["url"] == "https://Example.org/m/cells/vllm/1.0/alpha.html"

    path = _write_doc(tmp_path, _doc())
    assert main(["lookup", "alpha", "--json", "--matrix", str(path)]) == EXIT_OK
    url = json.loads(capsys.readouterr().out)["cells"][0]["url"]
    assert url == (tmp_path.resolve() / "cells" / "vllm" / "1.0" / "alpha.html").as_uri()


def test_render_site_seo_without_site_url(tmp_path: Path) -> None:
    out = tmp_path / "site"
    html = render_site(_write(tmp_path, _sample_runs()), out).read_text(encoding="utf-8")
    assert '<meta name="description" content="Does your model' in html
    assert 'property="og:title"' in html
    assert "This is not a ranking." in html
    assert "canonical" not in html and "og:url" not in html and "og:image" not in html
    assert not (out / "sitemap.xml").exists()
    assert not (out / "robots.txt").exists()
    assert (out / "assets" / "social.png").is_file()


def test_render_site_with_site_url(tmp_path: Path) -> None:
    out = tmp_path / "site"
    index = render_site(_write(tmp_path, _sample_runs()), out, site_url="https://example.org/matrix")
    html = index.read_text(encoding="utf-8")
    assert '<link rel="canonical" href="https://example.org/matrix/">' in html
    assert '<meta property="og:image" content="https://example.org/matrix/assets/social.png">' in html
    assert 'content="summary_large_image"' in html
    rel = cell_path("vllm", "0.30.0", "qwen3-hermes")
    cell_html = (out / rel).read_text(encoding="utf-8")
    assert f'<link rel="canonical" href="https://example.org/matrix/{rel}">' in cell_html
    assert "How vLLM 0.30.0&#39;s own parsers handle" in cell_html
    sitemap = (out / "sitemap.xml").read_text(encoding="utf-8")
    assert sitemap.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert "<loc>https://example.org/matrix/</loc>" in sitemap
    assert f"<loc>https://example.org/matrix/{rel}</loc>" in sitemap
    assert sitemap.count("<url>") == len(list((out / "cells").rglob("*.html")))  # the index, and no unsupported cell
    assert "https%3A%2F%2Fexample.org%2Fmatrix%2Fbadges%2Fvllm%2Fqwen3-hermes.json" in cell_html  # badge snippets


@pytest.mark.parametrize(
    "bad", ["example.org", "ftp://example.org/", "https://example.org/?x=1", "javascript:alert(1)"]
)
def test_render_site_rejects_bad_site_url(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="site-url"):
        render_site(_write(tmp_path, _sample_runs()), tmp_path / "site", site_url=bad)


def test_cli_matrix_site_url(tmp_path: Path) -> None:
    results = _write(tmp_path, _sample_runs())
    out = tmp_path / "site"
    assert (
        main(["matrix", "--results", str(results), "--out", str(out), "--site-url", "https://example.org/"]) == EXIT_OK
    )
    assert (out / "sitemap.xml").is_file()
    assert main(["matrix", "--results", str(results), "--out", str(out), "--site-url", "nope"]) == EXIT_ERROR


def _report_links(page: Path) -> list[dict[str, str]]:
    from urllib.parse import parse_qs, urlsplit

    from canitoolcall.mismatch import PARAMS

    links = []
    for tag, attrs in _parse(page).tags:
        href = attrs.get("href") or ""
        if tag == "a" and href.startswith("https://github.com/redd34/canitoolcall/issues/new?"):
            query = parse_qs(urlsplit(href).query, strict_parsing=True)
            assert set(query) <= PARAMS and attrs.get("rel") == "nofollow"
            links.append({k: v[0] for k, v in query.items()})
    return links


def test_report_links_carry_only_public_facts(tmp_path: Path, sample_fixtures_dir: Path) -> None:
    (fixture,) = load_fixtures([sample_fixtures_dir])
    run = _run(cases=(_failing_case(),), digest=fixtures_digest([fixture]))
    out = tmp_path / "site"
    base = "https://example.org/p/"
    render_site(_write(tmp_path, [run]), out, fixtures_dir=sample_fixtures_dir, site_url=base)
    rel = cell_path("vllm", "0.30.0", "qwen3-hermes")
    facts = {
        "template": "result_mismatch.yml",
        "title": f"[mismatch] {SAMPLE_ID} on vllm 0.30.0 (abc123def4567890)",
        "fixture": SAMPLE_ID,
        "family": "qwen3-hermes",
        "engine": "vllm",
        "pin": "0.30.0 (abc123def4567890)",
        "run_date": "2026-09-25",
        "status": "fail",
    }
    cell_page = out / rel
    assert _report_links(cell_page) == [{**facts, "scope": "fixture", "page": f"{base}{rel}#{anchor_for(SAMPLE_ID)}"}]
    html = cell_page.read_text(encoding="utf-8")
    assert f'Report a mismatch<span class="sr-only"> for {SAMPLE_ID}</span>' in html
    assert "Nothing is sent until you review the draft" in html

    model = "Qwen/Qwen3-0.6B"
    model_page = model_path("vllm", "0.30.0", "qwen3-hermes", model)
    by_model = {**facts, "model": model, "page": base + model_page}
    links = _report_links(out / model_page)
    overall = {k: v for k, v in by_model.items() if k != "fixture"}
    overall.update(title=f"[mismatch] {model} on vllm 0.30.0 (abc123def4567890)", scope="model, direct evidence")
    assert links == [overall, {**by_model, "scope": "fixture, direct"}]
    # Nothing from the run beyond those facts: no raw output, observed parse or local path.
    flat = json.dumps(links)
    assert "tool_call" not in flat and "get_weather" not in flat and str(tmp_path) not in flat


def test_report_links_without_site_url_or_model_pages(tmp_path: Path) -> None:
    snapshot = Path(__file__).parents[2] / "results" / "2026-11-15"
    out = tmp_path / "site"
    render_site(snapshot, out)
    assert not (out / "models").exists()
    cells = json.loads((out / "matrix.json").read_text(encoding="utf-8"))["cells"]
    reported = 0
    for cell in cells:
        for link in _report_links(out / cell["page"]):
            assert link["page"].startswith(cell["page"] + "#f-")
            assert link["engine"] == cell["engine"] and link["pin"].startswith(cell["engine_version"])
            reported += 1
    assert reported
