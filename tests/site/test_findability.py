"""The site's search, links to retired versions, sitemap and headline counts, on real replay results."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from canitoolcall.adapters import ENGINE_TITLES, ENGINES
from canitoolcall.fixtures import load_fixtures, repo_root
from canitoolcall.matrix import render_site

BASE = "https://example.org/canitoolcall/"
SNAPSHOT = "results/2027-01-01"

# Just enough of a browser for the two scripts: elements by id, and text and links of what they add.
DOM = """
const fs = require('fs');
const [script, data, quant, path, queries] = process.argv.slice(1);
const made = () => ({textContent: '', value: '', hidden: true, dataset: {quant}, options: [], length: 1, children: [],
  append(...c) { this.children.push(...c); }, replaceChildren() { this.children = []; this.textContent = ''; },
  add() {}, focus() {}});
const els = {};
global.document = {getElementById: id => els[id] ??= made(), createElement: made};
global.location = new URL('https://example.org' + path);
global.window = {addEventListener() {}};
global.Option = function () {};
const source = JSON.parse(fs.readFileSync(data, 'utf8'));
document.getElementById(source.pages ? 'moved-data' : 'finder-data').textContent = JSON.stringify(source);
eval(fs.readFileSync(script, 'utf8'));
const out = JSON.parse(queries).map(query => {
  els.model.value = query;
  els.model.oninput();
  return [els.answer.textContent, els.answer.children.map(c => c.textContent)];
});
console.log(JSON.stringify(source.pages
  ? {hidden: els.moved?.hidden ?? true, old: els.old?.textContent,
     text: els.current?.textContent, href: els.current?.href}
  : out));
"""


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = repo_root()
    if root is None or not (root / SNAPSHOT).is_dir():
        pytest.skip("needs the committed results")
    out = tmp_path_factory.mktemp("site")
    render_site(root / SNAPSHOT, out, site_url=BASE)
    return out


def _run(site: Path, tmp_path: Path, page: str, script: str, path: str, queries: list[str]) -> object:
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    text = (site / page).read_text(encoding="utf-8")
    found = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', text, re.S)
    assert found
    data = tmp_path / "data.json"
    data.write_text(found[1], encoding="utf-8")
    quant = re.search(r'data-quant="([^"]+)"', text)
    args = [str(site / "assets" / script), str(data), html.unescape(quant[1]) if quant else "", path]
    run = subprocess.run(
        [node, "-e", DOM, *args, json.dumps(queries)], capture_output=True, text=True, timeout=60, check=True
    )
    return json.loads(run.stdout)


def _find(site: Path, tmp_path: Path, *queries: str) -> list[tuple[str, list[str]]]:
    found = _run(site, tmp_path, "index.html", "finder.js", "/canitoolcall/", list(queries))
    assert isinstance(found, list)
    return [(text, names) for text, names in found]


def test_finder_accepts_names_as_people_type_them(site: Path, tmp_path: Path) -> None:
    expected = {
        "gemma 4": "google/gemma-4-31B-it",
        "gemma4": "google/gemma-4-31B-it",
        "llama 3.3": "meta-llama/Llama-3.3-70B-Instruct",
        "llama3.1": "meta-llama/Llama-3.1-8B-Instruct",
        "gpt oss": "openai/gpt-oss-20b",
        "glm4.7": "zai-org/GLM-4.7",
        "mistral small": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "kimi k2": "moonshotai/Kimi-K2-Instruct",
        "qwen 27b": "Qwen/Qwen3.8-27B",
        "gemma-4-3": "google/gemma-4-31B-it",
        "emma": "google/gemma-4-31B-it",
        "https://huggingface.co/google/gemma-4": "google/gemma-4-31B-it",
    }
    for query, (text, names) in zip(expected, _find(site, tmp_path, *expected), strict=True):
        assert expected[query] in names, query
        assert "Candidates" not in text, query
    # The address of a listed repository is that repository.
    ((text, _),) = _find(site, tmp_path, "https://huggingface.co/google/gemma-4-31B-it")
    assert text == "Choose an engine to see its replay."
    # 3.8 is a version, not "3" and "8B".
    ((_, names),) = _find(site, tmp_path, "qwen3.8")
    assert names == ["Qwen/Qwen3.8-27B"]


def test_finder_offers_originals_for_tags_and_builds_as_candidates_only(site: Path, tmp_path: Path) -> None:
    expected = {
        "gemma4:31b": ["google/gemma-4-31B-it"],
        "qwen3:8b": ["Qwen/Qwen3-8B"],
        "qwen3.8:27b": ["Qwen/Qwen3.8-27B"],
        "gpt-oss:20b": ["openai/gpt-oss-20b"],
        "qwen3-coder:30b": ["Qwen/Qwen3-Coder-30B-A3B-Instruct"],
        "llama3.1:8b-instruct-q4_K_M": ["meta-llama/Llama-3.1-8B-Instruct"],
        "unsloth/Qwen3.8-27B-GGUF": ["Qwen/Qwen3.8-27B"],
        "llama3.3:latest": ["meta-llama/Llama-3.3-70B-Instruct"],
    }
    for query, (text, names) in zip(expected, _find(site, tmp_path, *expected), strict=True):
        assert names == expected[query], query
        assert "Candidates only, not a result for that build" in text, query
    # A name with another size cannot be the original, but one that states no size can.
    ((_, names),) = _find(site, tmp_path, "deepseek-v3:671b")
    assert "deepseek-ai/DeepSeek-V3-0324" in names and not any(name.endswith("B") for name in names)
    for text, names in _find(site, tmp_path, "no-such-model", "no-such-model:7b", "gemma4:e4b", "gemma-4-e4b", ":"):
        assert names == [] and text.startswith("No verified model matches.")


def test_retired_version_links_to_the_listed_one(site: Path, tmp_path: Path) -> None:
    cells = {(c["engine"], c["family"]): c for c in json.loads((site / "matrix.json").read_bytes())["cells"]}
    cell = cells["vllm", "gemma4"]
    row = cell["models"]["google/gemma-4-31B-it"]["page"]
    for page, text in (
        (cell["page"], "Gemma 4 on vLLM 0.36.0"),
        (row, "google/gemma-4-31B-it on vLLM 0.36.0"),
    ):
        old = "/canitoolcall/" + page.replace("/0.36.0/", "/0.30.0/") + "#f-x"
        found = _run(site, tmp_path, "404.html", "moved.js", old, [])
        assert found == {"hidden": False, "old": "0.30.0", "text": text, "href": f"/canitoolcall/{page}#f-x"}
    for gone in ("cells/vllm/0.30.0/nope.html", "cells/nope/1/gemma4.html", "nope", ""):
        found = _run(site, tmp_path, "404.html", "moved.js", "/canitoolcall/" + gone, [])
        assert isinstance(found, dict) and found["hidden"]
    page = (site / "404.html").read_text(encoding="utf-8")
    assert f'href="{BASE}assets/style.css"' in page and f'src="{BASE}assets/moved.js"' in page
    assert "canonical" not in page


def test_sitemap_lists_only_pages_with_a_scored_or_disputed_case(site: Path) -> None:
    sitemap = (site / "sitemap.xml").read_text(encoding="utf-8")
    listed = set(re.findall(r"<loc>([^<]+)</loc>", sitemap))
    rows = []
    for c in json.loads((site / "matrix.json").read_bytes())["cells"]:
        rows += [c, *c.get("models", {}).values()]
    empty = {r["page"] for r in rows if r["status"] == "unsupported" and "disputed" not in r}
    assert empty and len(empty) < len(rows)
    listed = {url for url in listed if not url.startswith(BASE + "findings/")}  # see test_findings.py
    assert listed == {BASE} | {BASE + r["page"] for r in rows if r["page"] not in empty}
    assert all((site / page).is_file() for page in empty)


def _headline(path: Path) -> str:
    found = re.search(r'<p class="headline.*?</p>', path.read_text(encoding="utf-8"), re.S)
    assert found
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", found[0])).split())


def test_headlines_say_what_was_tested_and_where_it_fails(site: Path) -> None:
    cells = {(c["engine"], c["family"]): c for c in json.loads((site / "matrix.json").read_bytes())["cells"]}
    mistral = cells["ollama", "mistral"]
    assert _headline(site / mistral["page"]) == (
        "✗ fail 30 of 31 ordinary cases match 39 of 52 cases tested "
        "28 exactly · 2 apart from edge whitespace · 1 fail "
        "Cut-off or malformed output: 6 of 6 match 2 disputed, not counted"
    )
    ministral = mistral["models"]["mistralai/Ministral-3-14B-Reasoning-2512"]
    assert ministral["status"] == "pass" and ministral["counts"]["unsupported"] == 10
    assert _headline(site / ministral["page"]) == ("✓ pass 3 of 3 ordinary cases match 3 of 13 cases tested 3 exactly")
    assert '<p class="headline partial">' in (site / ministral["page"]).read_text(encoding="utf-8")
    qwen = cells["llamacpp", "qwen3-xml"]["models"]["Qwen/Qwen3.8-27B"]
    assert (qwen["status"], qwen["counts"]["fail"]) == ("fail", 2)
    assert _headline(site / qwen["page"]) == (
        "✗ fail 20 of 20 ordinary cases match 4 exactly · 16 apart from edge whitespace "
        "Cut-off or malformed output: 2 of 4 match (the only failures)"
    )
    index = (site / "index.html").read_text(encoding="utf-8")
    partial = [c for c in cells.values() if c["status"] == "pass" and c["counts"]["unsupported"] * 2 > c["total"]]
    assert index.count("s-pass partial") == len(partial)  # none in this snapshot: no family passes as a whole
    assert (
        "on Ollama 0.40.26: fail; 30 of 31 ordinary cases match; "
        "cut-off or malformed output: 6 of 6 match; 39 of 52 cases tested"
    ) in index
    assert "100% strict pass" not in index
    # The family page's own table must not show 3 of 13 cases as a plain green pass either.
    row = re.search(
        r"Ministral-3-14B-Reasoning-2512</a></th>\s*<td([^>]*)>", (site / mistral["page"]).read_text(encoding="utf-8")
    )
    assert row and "partial" in row[1]


def test_recovery_failures_are_not_called_the_only_ones_beside_disputed_failures(site: Path) -> None:
    seen = set()
    for c in json.loads((site / "matrix.json").read_bytes())["cells"]:
        for row in (c, *c.get("models", {}).values()):
            if "(the only failures)" in _headline(site / row["page"]):
                assert not row.get("disputed", {}).get("counts", {}).get("fail"), row["page"]
                seen.add(row["page"])
    assert seen


def test_ordinary_and_recovery_counts_add_up_to_the_published_ones(site: Path) -> None:
    """Ordinary soft passes can only be edge whitespace: the other kind needs an expected error."""
    assert all(f.expected is not None for f in load_fixtures() if not f.truncated and "malformed" not in f.tags)
    index = (site / "index.html").read_text(encoding="utf-8")
    shown = {}
    for page, cell in re.findall(r'<a class="cell-link" href="([^"]+)"[^>]*>(.*?)</td>', index, re.S):
        found = re.findall(r"(\d+) of (\d+) (?:ordinary cases )?match", cell)
        shown[page] = (sum(int(good) for good, _ in found), sum(int(n) for _, n in found))
    for c in json.loads((site / "matrix.json").read_bytes())["cells"]:
        n = c["counts"]
        good = n["pass"] + n["soft_pass"]
        withheld = c.get("disputed", {}).get("headline_withheld")
        assert shown[c["page"]] == ((0, 0) if withheld else (good, good + n["fail"])), c["page"]


def test_result_pages_are_titled_in_plain_words(site: Path) -> None:
    assert ENGINE_TITLES.keys() == ENGINES.keys()
    cells = {(c["engine"], c["family"]): c for c in json.loads((site / "matrix.json").read_bytes())["cells"]}
    cell = cells["llamacpp", "gemma4"]
    page = (site / cell["page"]).read_text(encoding="utf-8")
    assert "<title>Gemma 4 tool calling on llama.cpp · CanIToolCall</title>" in page
    assert "Gemma 4 (&lt;|tool_call&gt;call:NAME{...} object notation)</p>" in page
    model = (site / cell["models"]["google/gemma-4-31B-it"]["page"]).read_text(encoding="utf-8")
    assert "<title>gemma-4-31B-it tool calling on llama.cpp · CanIToolCall</title>" in model
    titles = [
        re.search(r"<title>(.*?)</title>", p.read_text(encoding="utf-8"))[1]  # type: ignore[index]
        for p in [*site.glob("cells/**/*.html"), *site.glob("models/**/*.html")]
    ]
    assert len(titles) == len(set(titles))


def test_model_page_descriptions_do_not_claim_the_model_was_run(site: Path) -> None:
    """Most cases are template renders or engine tests, and a shared row replays none of this model's own."""
    evidence = {
        "direct": "Direct evidence.",
        "mixed": "Mixed evidence: some scored cases use another model with the same format.",
        "shared": "Shared evidence: every scored case uses another model with the same format.",
        "unscored": "Unscored: no case has a counted result.",
    }
    seen = set()
    for c in json.loads((site / "matrix.json").read_bytes())["cells"]:
        for model, row in c.get("models", {}).items():
            text = (site / row["page"]).read_text(encoding="utf-8")
            found = re.search(r'name="description" content="([^"]*)"', text)
            assert found
            described = html.unescape(found[1])
            start = (
                f"How {ENGINE_TITLES[c['engine']]} {c['engine_version']}'s own parsers handle the format of {model}, "
            )
            basis = row["evidence"]["basis"]
            assert described.startswith(start) and described.endswith(evidence[basis]), row["page"]
            assert ("match" in described) == (
                basis != "unscored" and not row.get("disputed", {}).get("headline_withheld")
            ), row["page"]
            assert "; Cut-off" not in described
            seen.add(basis)
    assert {"direct", "shared", "unscored"} <= seen


def test_failure_details_keep_repeated_spaces(site: Path) -> None:
    css = (site / "assets" / "style.css").read_text(encoding="utf-8")
    assert ".detail { white-space: pre-wrap; }" in css
    cells = {(c["engine"], c["family"]): c for c in json.loads((site / "matrix.json").read_bytes())["cells"]}
    cell = cells["ollama", "gemma4"]
    for page in (cell["page"], cell["models"]["google/gemma-4-31B-it"]["page"]):
        text = html.unescape((site / page).read_text(encoding="utf-8"))
        assert re.search(r'<span class="[^"]*\bdetail">[^<]*Some text before  after', text), page
