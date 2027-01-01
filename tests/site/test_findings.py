"""Finding pages: fails and passes come from the results, and lookup links to the pages."""

from __future__ import annotations

import html
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from canitoolcall.adapters import ENGINES
from canitoolcall.findings import Finding, load_findings
from canitoolcall.fixtures import fixtures_digest, load_fixtures, repo_root
from canitoolcall.lookup import LookupFailure, check_version, format_table, lookup
from canitoolcall.matrix import load_results_file, render_site

SITE = "https://example.org/canitoolcall/"
SNAPSHOT = "2027-01-01"


def _root() -> Path:
    root = repo_root()
    if root is None or not (root / "results" / SNAPSHOT).is_dir():
        pytest.skip("needs the committed results")
    return root


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One run of SGLang and one of transformers on two Gemma 4 cases, with statuses set by the test."""
    root, out = _root(), tmp_path_factory.mktemp("results")
    ids = ["gemma4/marker-in-arguments", "gemma4/nested-objects-and-arrays"]
    digest = fixtures_digest(f for f in load_fixtures([root / "fixtures" / "gemma4"]) if f.id in ids)
    for engine in ("sglang", "transformers", "llamacpp"):
        status = "pass" if engine == "llamacpp" else "fail"
        checks = [
            {"check": "expected_match", "strategy": "nonstream", "status": "pass" if engine == "sglang" else status},
            {"check": "expected_match", "strategy": "one", "status": status},
        ]
        cases = [
            {"fixture_id": ids[0], "family": "gemma4", "status": status, "checks": checks},
            {"fixture_id": ids[1], "family": "gemma4", "status": "pass", "checks": [{**checks[1], "status": "pass"}]},
        ]
        _write(out / f"{engine}.json", engine, digest, cases)
    return out


def _write(path: Path, engine: str, digest: str, cases: list[dict[str, Any]]) -> None:
    old = load_results_file(_root() / "results" / SNAPSHOT / "sglang-1.0.1.json.gz").to_dict()
    counts = {s: sum(c["status"] == s for c in cases) for s in ("pass", "soft_pass", "fail", "error", "unsupported")}
    old["engine"] = {"name": engine, "version": "9.9.9"}
    old["run"]["fixtures_digest"] = digest
    old["summary"] = {"totals": counts, "by_family": {"gemma4": counts}}
    old["cases"] = cases
    path.write_text(json.dumps(old), encoding="utf-8")


FINDING = Finding(
    id="marker",
    title="Call lost at </tool_call>",
    symptom="The value ends at `</tool_call>`.",
    fixtures=["gemma4/marker-in-arguments", "gemma4/nested-objects-and-arrays"],
    causes={"sglang": {"checked": "1.0.1", "text": "It <cuts> the value."}},
    upstream=["https://github.com/vllm-project/vllm/issues/45167"],
)


def _text(page: Path) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", page.read_text(encoding="utf-8"))))


@pytest.fixture(scope="module")
def site(results: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    render_site(results, out, site_url=SITE, findings=[FINDING], disputes=[])
    return out


def test_page_lists_where_it_fails_now(site: Path) -> None:
    text = _text(site / "findings" / "marker.html")
    assert re.search(r"Fails in\s*SGLang 9\.9\.9 \(1 of 2 cases, only when streaming\)", text)
    assert re.search(r"Also fails in\s*HF transformers 9\.9\.9 \(1 of 2 cases\)\. We have not confirmed", text)
    assert re.search(r"Passes in\s*llama\.cpp 9\.9\.9 ", text)
    assert "On SGLang 9.9.9 these cases fail only when streaming." in text
    raw = (site / "findings" / "marker.html").read_text(encoding="utf-8")
    assert "It &lt;cuts&gt; the value." in raw and "<code>&lt;/tool_call&gt;</code>" in raw
    assert 'href="../cells/sglang/9.9.9/gemma4.html#f-gemma4-marker-in-arguments"' in raw
    assert ">vllm#45167</a>" in raw
    assert f"<loc>{SITE}findings/marker.html</loc>" in (site / "sitemap.xml").read_text(encoding="utf-8")
    assert "findings/index.html" in (site / "index.html").read_text(encoding="utf-8")


def test_links_from_results_and_lookup(site: Path) -> None:
    data = json.loads((site / "matrix.json").read_text(encoding="utf-8"))
    schema = json.loads((_root() / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(data)
    check_version(data)
    assert data["findings"] == [{"id": "marker", "title": FINDING.title, "page": "findings/marker.html"}]
    found = {c["engine"]: c["findings"] for c in data["cells"]}
    assert found == {"sglang": ["marker"], "transformers": [], "llamacpp": []}  # only where the cause is confirmed
    for c in data["cells"]:
        pages = [c["page"], *(row["page"] for row in c["models"].values())]
        for page in pages:
            linked = "findings/marker.html" in (site / page).read_text(encoding="utf-8")
            assert linked == (c["engine"] == "sglang")

    link = {"id": "marker", "title": FINDING.title, "url": f"{SITE}findings/marker.html"}
    for query in ("gemma4", "google/gemma-4-31B-it"):
        result = lookup(data, query, base_url=SITE)
        assert {c["engine"]: c["findings"] for c in result["cells"]} == {
            "sglang": [link],
            "transformers": [],
            "llamacpp": [],
        }
        assert f"Known bug on sglang: {FINDING.title}. {link['url']}" in format_table(result)

    data["findings"][0]["page"] = "https://example.com/x"
    with pytest.raises(LookupFailure, match="outside the site"):
        check_version(data)
    del data["findings"]
    for c in data["cells"]:
        del c["findings"]
    assert all(c["findings"] is None for c in lookup(data, "gemma4")["cells"])  # an older matrix: unknown


def test_fixed_and_untested_findings_keep_a_page_that_says_so(results: Path, tmp_path: Path) -> None:
    causes = {"llamacpp": {"checked": "1", "text": "x"}}
    fixed = replace(FINDING, id="fixed", fixtures=["gemma4/nested-objects-and-arrays"], causes=causes)
    untested = replace(fixed, id="untested", fixtures=["gemma4/numeric-arguments"])
    render_site(results, tmp_path, findings=[fixed, untested], disputes=[])
    assert re.search(r"Fails in\s*no tested version any more", _text(tmp_path / "findings" / "fixed.html"))
    assert re.search(r"Fails in\s*not tested in these results", _text(tmp_path / "findings" / "untested.html"))


def test_unverified_runs_are_not_used(results: Path, tmp_path: Path) -> None:
    data = json.loads((results / "sglang.json").read_text(encoding="utf-8"))
    data["run"]["fixtures_digest"] = "0" * 64
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "sglang.json").write_text(json.dumps(data), encoding="utf-8")
    render_site(tmp_path / "results", tmp_path / "site", findings=[FINDING], disputes=[])
    assert "SGLang 9.9.9" not in _text(tmp_path / "site" / "findings" / "marker.html")
    cell = json.loads((tmp_path / "site" / "matrix.json").read_text(encoding="utf-8"))["cells"][0]
    assert "findings" not in cell


def test_committed_findings() -> None:
    root, findings = _root(), load_findings()
    corpus = {f.id for f in load_fixtures([root / "fixtures"])}
    reports = (root / "docs" / "upstream-reports.md").read_text(encoding="utf-8")
    assert len({f.id for f in findings}) == len(findings)
    # Pages are permanent: add ids here, never rename or remove one.
    assert {f.id for f in findings} >= {
        "deepseek-v3-streamed-call-lost",
        "deepseek-v4-self-closing-call",
        "gemma4-key-with-spaces",
        "gemma4-nested-number-as-string",
        "glm45-think-tag-in-reasoning",
        "gpt-oss-call-as-content",
        "llama3-json-answer-missing",
        "marker-text-in-argument",
        "missing-closing-tag-drops-argument",
        "none-returned-as-string",
    }
    for f in findings:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", f.id)
        assert f.fixtures and set(f.fixtures) <= corpus, f.id
        assert f.causes and f.causes.keys() <= set(ENGINES), f.id
        assert all(c.keys() == {"checked", "text"} for c in f.causes.values()), f.id
        assert f.workaround is None or f.workaround["url"].startswith("https://"), f.id
        # Their states are kept in one place.
        assert f.upstream and all(f"({url})" in reports for url in f.upstream), f.id
