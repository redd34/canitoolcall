"""Derive coverage facts from one committed snapshot and the corpus, and keep the docs in step.

    uv run python scripts/coverage_facts.py           # rewrite docs/coverage-facts.json and the generated blocks
    uv run python scripts/coverage_facts.py --check   # exit 1 if a fact is out of date; changes nothing

The snapshot is the newest ``results/YYYY-MM-DD/`` (or ``--snapshot DIR``). Counts are the
matrix's own case statuses (:func:`canitoolcall.matrix.build_matrix`), pins come from the
adapters, and the corpus totals from ``fixtures/``.

Tables between ``<!-- BEGIN generated:NAME -->`` and ``<!-- END generated:NAME -->`` markers
are rewritten. Facts inside hand-written sentences are only checked (:data:`PROSE`). Only the
files named here are touched or checked: release notes, past CHANGELOG entries and older
snapshot READMEs are historical and stay as written.
"""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from canitoolcall import SPEC_VERSION
from canitoolcall.adapters import ENGINES, adapter_class
from canitoolcall.disputes import load_disputes
from canitoolcall.fixtures import fixtures_digest, load_fixtures
from canitoolcall.matrix import build_matrix, load_results, results_files
from canitoolcall.results import Status

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("docs/coverage-facts.json")
COMMAND = "uv run python scripts/coverage_facts.py"
SITE = "https://redd34.github.io/canitoolcall/"
LABELS = {
    "vllm": "vLLM",
    "vllm_rust": "vLLM Rust",
    "sglang": "SGLang",
    "llamacpp": "llama.cpp",
    "ollama": "Ollama",
    "transformers": "HF transformers",
    "mlx_lm": "mlx-lm",
}
STATUSES = (Status.PASS, Status.SOFT_PASS, Status.FAIL, Status.ERROR, Status.UNSUPPORTED)
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def word(n: int) -> str:
    return WORDS[n] if n < len(WORDS) else str(n)


def newest_snapshot(root: Path = ROOT) -> Path:
    dated = [p for p in (root / "results").glob("20[0-9][0-9]-[01][0-9]-[0-3][0-9]") if results_files(p)]
    if not dated:
        raise ValueError("no dated snapshot under results/")
    return max(dated)


def pin_label(pin: str) -> str:
    """How docs write a pin: a full commit hash is shortened to 8 characters."""
    return pin[:8] if re.fullmatch(r"[0-9a-f]{40}", pin) else pin


def facts(snapshot: Path, root: Path = ROOT) -> dict[str, Any]:
    """The coverage-facts manifest for ``snapshot`` and the corpus under ``root``."""
    runs = load_results(snapshot)
    if not runs:
        raise ValueError(f"{snapshot}: no results files")
    if unknown := sorted({r.engine.name for r in runs} - ENGINES.keys()):
        raise ValueError(f"{snapshot}: engines not in the registry: {', '.join(unknown)}")
    if missing := sorted(ENGINES.keys() - LABELS.keys()):
        raise ValueError(f"add a display label for {', '.join(missing)} to LABELS in scripts/coverage_facts.py")
    digests = {r.run.fixtures_digest for r in runs}
    if len(digests) != 1:
        raise ValueError(f"{snapshot}: runs replayed different fixtures ({len(digests)} digests)")
    matrix = build_matrix(runs)  # as replayed: disputed results are counted here and totalled below
    disputed = sum(c.disputed_cases for c in build_matrix(runs, load_disputes()).cells)
    if len({name for name, _ in matrix.engines}) != len(matrix.engines):
        raise ValueError(f"{snapshot}: more than one version of an engine")
    fixtures = load_fixtures([root / "fixtures"])
    pins = {name: adapter_class(name).pinned_version for name in ENGINES}
    engines: list[dict[str, Any]] = []
    for run in sorted(matrix.runs, key=lambda r: list(ENGINES).index(r.engine.name)):
        name, version = run.engine.name, run.engine.version
        counts = dict.fromkeys((s.value for s in STATUSES), 0)
        for cell in matrix.cells:
            if (cell.engine, cell.engine_version) == (name, version):
                for status in counts:
                    counts[status] += cell.counts[status]
        engines.append(
            {
                "name": name,
                "label": LABELS[name],
                "version": version,
                "commit": run.engine.commit,
                "matches_pin": version == pin_label(pins[name]),
                "python": run.run.python,
                "platform": run.run.platform,
                "finished_at": run.run.finished_at,
                "counts": counts,
            }
        )
    totals = {s: sum(e["counts"][s] for e in engines) for s in engines[0]["counts"]}
    rel = snapshot.resolve().relative_to(root.resolve()).as_posix()
    (digest,) = digests
    return {
        "generated_by": COMMAND,
        "spec_version": SPEC_VERSION,
        "corpus": {
            "fixtures": len(fixtures),
            "families": sorted({fx.family for fx in fixtures}),
            "fixtures_digest": fixtures_digest(fixtures),
        },
        "snapshot": {
            "date": snapshot.name,
            "path": rel,
            "fixtures": len({c.fixture_id for r in runs for c in r.cases}),
            "families": len(matrix.families),
            "fixtures_digest": digest,
            "matches_corpus": digest == fixtures_digest(fixtures),
            "totals": totals,
            "disputed": disputed,
        },
        "engines": engines,
        "pins": pins,
        "links": {"site": SITE, "matrix_json": f"{SITE}matrix.json", "snapshot_readme": f"{rel}/README.md"},
    }


# --------------------------------------------------------------------------- generated blocks


def _row(cells: list[Any]) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


def results_table(m: dict[str, Any]) -> str:
    """README "Latest results": one row per engine of the snapshot."""
    head = [
        "| Engine | Version | Pass | Soft pass | Fail | Error | Unsupported |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows = [_row([e["label"], e["version"], *e["counts"].values()]) for e in m["engines"]]
    return "\n".join(head + rows)


def snapshot_table(m: dict[str, Any]) -> str:
    """The snapshot README's table: engine names as the reports spell them, with the interpreter."""
    head = [
        "| Engine | Pin | Python | Pass | Soft pass | Fail | Error | Unsupported |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    engines = sorted(m["engines"], key=lambda e: e["name"])
    rows = [_row([e["name"], e["version"], e["python"], *e["counts"].values()]) for e in engines]
    return "\n".join(head + rows)


BLOCKS: tuple[tuple[str, str, Callable[[dict[str, Any]], str]], ...] = (
    ("README.md", "results-table", results_table),
    ("{snapshot}/README.md", "snapshot-table", snapshot_table),
)
"""(path, block name, renderer). ``{snapshot}`` is the manifest's snapshot path."""


def replace_block(text: str, name: str, body: str) -> str:
    begin = f"<!-- BEGIN generated:{name} ({COMMAND}) -->"
    end = f"<!-- END generated:{name} -->"
    start, stop = text.find(begin), text.find(end)
    if start < 0 or stop < start:
        raise ValueError(f"missing markers {begin} ... {end}")
    return f"{text[: start + len(begin)]}\n{body}\n{text[stop:]}"


# --------------------------------------------------------------------------- hand-written facts


def _engine_terms(m: dict[str, Any], raw: bool) -> list[str]:
    return [name if raw else LABELS[name].removeprefix("HF ") for name in m["pins"]]


def _pin_rule(path: str, engine: str, written: str, indented: bool) -> tuple[str, str]:
    """A pins table row ``| <written> | <pin> ...``; an indented row sits inside a list item."""
    lead = r"^ +\| " if indented else r"^\| "
    return path, lead + re.escape(written) + r" \| `?(?P<pin_" + engine + r">[^\s|`]+)"


PROSE: tuple[tuple[str, str], ...] = (
    (
        "README.md",
        r"The \[(?P<label>\w+ \d+) snapshot\]\((?P<readme>[^)]+)\) covers (?P<fixtures>\d+) fixtures"
        r" across (?P<engines>\w+) engines",
    ),
    ("README.md", r"The (?P<fail>\d+) failing cases"),
    ("README.md", r"- (?P<disputed>\d+) of these results are \[disputed\]"),
    ("README.md", r"Fixture \((?P<corpus_fixtures>\d+) total"),
    (
        "README.md",
        r"`canitoolcall matrix --results (?P<path>[^`]+)` renders the \[(?P<engines>\w+)-engine snapshot\]"
        r"\((?P<readme>[^)]+)\)",
    ),
    ("README.md", r"\*\*Model families:\*\* (?P<families>[^.]+)\."),
    ("README.md", r"tool-call parser<br/>\((?P<engine_labels>[^)]+)\)"),
    ("README.md", r"<br/>(?P<engine_labels>vLLM · [^<]+)<br/>"),
    *(_pin_rule("README.md", name, label, True) for name, label in LABELS.items()),
    ("{snapshot}/README.md", r"^# (?P<engines>\w+)-engine snapshot, (?P<label>\w+ \d+), (?P<year>\d{4})$"),
    ("{snapshot}/README.md", r"with the same (?P<fixtures>\d+) fixtures"),
    ("{snapshot}/README.md", r"Fixture digest `(?P<fixtures_digest>[0-9a-f]+)`"),
    ("{snapshot}/README.md", r"counted (?P<fail>\d+) failed cases and (?P<errors>\w+) harness errors"),
    ("llms.txt", r"inference engines \((?P<engine_labels>[^)]+)\)"),
    ("AGENTS.md", r"inference engines \((?P<engine_labels>[^)]+)\)"),
    ("AGENTS.md", r"pinned engine env \((?P<engine_names>[^)]+)\)"),
    ("site/templates/base.html", r"parsers in (?P<engine_labels>vLLM.+?), streaming included"),
    ("spec/README.md", r"^# CanIToolCall fixture spec v(?P<spec_version>[\d.]+)$"),
    *(_pin_rule("docs/DESIGN.md", name, name, False) for name in ENGINES),
)
"""(path, pattern). Every pattern must match at least once, and each named group must equal its fact."""


def expected_values(m: dict[str, Any]) -> dict[str, str]:
    snap, d = m["snapshot"], date.fromisoformat(m["snapshot"]["date"])
    return {
        "label": f"{calendar.month_name[d.month]} {d.day}",
        "year": str(d.year),
        "readme": m["links"]["snapshot_readme"],
        "path": snap["path"],
        "fixtures": str(snap["fixtures"]),
        "fixtures_digest": snap["fixtures_digest"],
        "corpus_fixtures": str(m["corpus"]["fixtures"]),
        "engines": word(len(m["engines"])),
        "fail": str(snap["totals"][Status.FAIL.value]),
        "disputed": str(snap["disputed"]),
        "errors": word(snap["totals"][Status.ERROR.value]),
        "families": ", ".join(m["corpus"]["families"]),
        "engine_labels": ", ".join(_engine_terms(m, raw=False)),
        "engine_names": ", ".join(_engine_terms(m, raw=True)),
        "spec_version": m["spec_version"],
        **{f"pin_{name}": pin_label(pin) for name, pin in m["pins"].items()},
    }


def _found(group: str, value: str, m: dict[str, Any]) -> str:
    """The fact as written, normalized the way :func:`expected_values` spells it."""
    if group == "families":
        return ", ".join(sorted(re.findall(r"`([^`]+)`", value)))
    if group in ("engine_labels", "engine_names"):
        return ", ".join(t for t in _engine_terms(m, raw=group == "engine_names") if t in value)
    return value.lower() if group in ("engines", "errors") else value


def prose_problems(path: str, text: str, m: dict[str, Any]) -> list[str]:
    expected = expected_values(m)
    problems = []
    for rule_path, pattern in PROSE:
        if rule_path.format(snapshot=m["snapshot"]["path"]) != path:
            continue
        matches = list(re.finditer(pattern, text, re.MULTILINE))
        if not matches:
            problems.append(f"{path}: no text matches /{pattern}/; restore the sentence or update PROSE in {COMMAND}")
        for match in matches:
            line = text.count("\n", 0, match.start()) + 1
            for group, value in match.groupdict().items():
                want = expected[group]
                if _found(group, value, m) != want:
                    problems.append(f"{path}:{line}: says {value!r}, the facts say {want!r}; edit it by hand")
    return problems


# --------------------------------------------------------------------------- main


def covered_paths(m: dict[str, Any]) -> list[str]:
    paths = [b[0] for b in BLOCKS] + [p[0] for p in PROSE]
    return sorted({p.format(snapshot=m["snapshot"]["path"]) for p in paths})


def render(m: dict[str, Any], root: Path = ROOT) -> dict[str, str]:
    """Every covered file's text with its generated blocks rewritten, plus the manifest."""
    out = {MANIFEST.as_posix(): json.dumps(m, indent=2, ensure_ascii=False) + "\n"}
    for path in covered_paths(m):
        text = (root / path).read_text(encoding="utf-8")
        for block_path, name, renderer in BLOCKS:
            if block_path.format(snapshot=m["snapshot"]["path"]) == path:
                try:
                    text = replace_block(text, name, renderer(m))
                except ValueError as e:
                    raise ValueError(f"{path}: {e}") from e
        out[path] = text
    return out


def problems(m: dict[str, Any], root: Path = ROOT) -> list[str]:
    """What disagrees with the facts ``m``, each naming the file and the fix. Writes nothing."""
    found = [
        f"scripts/engines/{name}.sh: does not mention the adapter pin {pin}; bring the two in step"
        for name, pin in m["pins"].items()
        if pin not in (root / "scripts" / "engines" / f"{name}.sh").read_text(encoding="utf-8")
    ]
    for path, text in render(m, root).items():
        current = root / path
        if not current.is_file() or current.read_text(encoding="utf-8") != text:
            found.append(f"{path}: generated facts are out of date; run {COMMAND}")
        if path != MANIFEST.as_posix():
            found += prose_problems(path, text, m)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", type=Path, help="results/YYYY-MM-DD directory (default: the newest)")
    parser.add_argument("--check", action="store_true", help="report what is out of date and change nothing")
    args = parser.parse_args(argv)
    snapshot = (args.snapshot or newest_snapshot()).resolve()
    try:
        m = facts(snapshot)
        if not args.check:
            for path, text in render(m).items():
                (ROOT / path).write_text(text, encoding="utf-8")
        found = problems(m)
    except (OSError, ValueError) as e:
        print(f"coverage_facts: {e}", file=sys.stderr)
        return 2
    for problem in found:
        print(problem, file=sys.stderr)
    if not found:
        print(f"coverage facts match {snapshot.name} and the corpus")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
