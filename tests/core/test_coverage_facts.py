"""Docs and site metadata state the counts, pins and links of the newest committed snapshot.

On failure, run ``uv run python scripts/coverage_facts.py``: it rewrites the generated tables
and lists the hand-written sentences to fix.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import coverage_facts

sys.path.pop(0)

ROOT = coverage_facts.ROOT


@pytest.fixture(scope="module")
def facts() -> dict[str, Any]:
    return coverage_facts.facts(coverage_facts.newest_snapshot())


def test_docs_match_the_coverage_facts(facts: dict[str, Any]) -> None:
    problems = coverage_facts.problems(facts)
    assert not problems, "\n".join([f"coverage facts drifted; run {coverage_facts.COMMAND}", *problems])


def test_a_changed_count_names_the_file_and_line(facts: dict[str, Any]) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    stated = f"covers {facts['snapshot']['fixtures']} fixtures"
    changed = text.replace(stated, f"covers {facts['snapshot']['fixtures'] + 1} fixtures")
    assert changed != text
    (problem,) = coverage_facts.prose_problems("README.md", changed, facts)
    line = text[: text.index(stated)].count("\n") + 1
    assert problem.startswith(f"README.md:{line}: says '{facts['snapshot']['fixtures'] + 1}'")


def test_a_changed_table_cell_is_regenerated(facts: dict[str, Any]) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    table = coverage_facts.results_table(facts)
    vllm = next(e for e in facts["engines"] if e["name"] == "vllm")
    row = next(r for r in table.splitlines() if r.startswith("| vLLM |"))
    changed = text.replace(row, row.replace(f" {vllm['counts']['pass']} |", f" {vllm['counts']['pass'] + 1} |"))
    assert changed != text
    assert coverage_facts.replace_block(changed, "results-table", table) == text


def test_historical_material_is_never_covered(facts: dict[str, Any]) -> None:
    current = facts["snapshot"]["path"] + "/"
    for path in coverage_facts.covered_paths(facts):
        assert not path.startswith("docs/release-notes/"), path
        assert path != "CHANGELOG.md"
        assert not path.startswith("results/") or path.startswith(current), path
