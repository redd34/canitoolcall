"""Static matrix site generator (``canitoolcall matrix``).

Reads ``results/*.json`` (spec/results.schema.json) and renders a static site:

* ``index.html``: verified model search, the family x engine@version grid (headline status, strict
  pass rate, soft passes shown separately, and the checks below 100 %), an
  engine x check pass-rate table, and the metadata of every run.
* ``cells/<engine>/<version>/<family>.html``: one page per cell with per-check
  pass rates and a drill-down for every non-passing fixture: the failing
  checks and strategies, the observed vs expected parse, the parser
  configuration, and a minimal repro command.
* ``models/<engine>/<version>/<family>/<model>-<hash>.html``: verified
  per-model results, with links back to matching fixtures in the family.
* ``findings/<id>.html``: confirmed bugs by symptom (:mod:`canitoolcall.findings`), with the
  engines that fail and pass taken from the results, and ``findings/index.html``.
* ``data/<file>.json``: the unmodified results files the site was built from.
* ``matrix.json``: the aggregated grid and each engine's freshness, for badges and other tools.

The matrix is built ONLY from real run files. The fixture corpus is read
optionally, to show a failing fixture's raw output and expected parse next
to what the engine produced. Only runs whose selected corpus still matches
``fixtures_digest`` get a per-model breakdown.

Only realistic chunking strategies count toward a status. Synthetic
strategies are reported separately (see docs/DESIGN.md): ``char:<seed>``
always, and multi-token strategies for engines that stream one token per event
(``run.synthetic_strategies`` in the results file).

Disputed cases (:mod:`canitoolcall.disputes`) stay on the pages with their reason,
but no status, count or rate includes them.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shlex
import shutil
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from canitoolcall import __version__
from canitoolcall.adapters import ENGINE_TITLES
from canitoolcall.chunking import ChunkStrategy
from canitoolcall.disputes import SCORED, Dispute, dispute_summary, headline, load_disputes
from canitoolcall.findings import Finding, load_findings, matching
from canitoolcall.fixtures import (
    Family,
    Fixture,
    default_fixtures_dir,
    fixtures_digest,
    load_families,
    load_fixtures,
    repo_root,
    spec_dir,
)
from canitoolcall.pins import version_date
from canitoolcall.results import CaseResult, CheckResult, ParseResult, RunResults, Status, worst_status

if TYPE_CHECKING:
    import jinja2

CHECKS: tuple[str, ...] = (
    "expected_match",
    "expected_error",
    "stream_equals_nonstream",
    "split_invariance",
    "no_leakage",
    "arguments_json",
    "arguments_schema",
    "parallel_order",
)
"""All checks, in display order (spec/README.md, "Checks")."""

COUNTED: tuple[Status, ...] = (Status.PASS, Status.SOFT_PASS, Status.FAIL, Status.ERROR)
"""Statuses that count toward a rate; ``unsupported`` never does."""

STATUS_LABELS: dict[str, str] = {
    Status.PASS.value: "pass",
    Status.SOFT_PASS.value: "soft pass",
    Status.FAIL.value: "fail",
    Status.ERROR.value: "error",
    Status.UNSUPPORTED.value: "unsupported",
}

STATUS_ICONS: dict[str, str] = {
    Status.PASS.value: "\N{CHECK MARK}",
    Status.SOFT_PASS.value: "\N{ALMOST EQUAL TO}",
    Status.FAIL.value: "\N{BALLOT X}",
    Status.ERROR.value: "!",
    Status.UNSUPPORTED.value: "\N{EN DASH}",
}


DISPUTES_DOC = "https://github.com/redd34/canitoolcall/blob/main/spec/README.md#disputed-results-15"
DISPUTED_LABEL = "disputed"
"""Shown instead of a status when a row's headline is withheld."""


def row_status_label(row: Mapping[str, Any]) -> str:
    """The headline of a ``matrix.json`` cell or model row in words."""
    return DISPUTED_LABEL if (row.get("disputed") or {}).get("headline_withheld") else STATUS_LABELS[row["status"]]


# --------------------------------------------------------------------------- aggregation


def is_realistic(strategy: str, synthetic: Collection[str] = ()) -> bool:
    """True for ``nonstream`` and every strategy the engine can actually produce.

    ``synthetic`` is the run's ``synthetic_strategies``. Unknown ids are
    treated as realistic, so they are never silently hidden.
    """
    if strategy in ("nonstream", "*"):
        return True
    if strategy in synthetic:
        return False
    try:
        return ChunkStrategy.parse(strategy).realistic
    except ValueError:
        return True


def case_status(case: CaseResult, synthetic: Collection[str] = ()) -> Status:
    """A case's matrix status: its status over realistic strategies only.

    It equals ``case.status`` unless the run included synthetic strategies.
    """
    if case.status is Status.UNSUPPORTED:
        return Status.UNSUPPORTED
    realistic = [c for c in case.checks if is_realistic(c.strategy, synthetic)]
    if len(realistic) == len(case.checks):
        return case.status
    statuses = [c.status for c in realistic if c.status is not Status.UNSUPPORTED]
    if case.harness_error is not None:
        statuses.append(Status.ERROR)
    return worst_status(statuses)


def _empty_counts() -> dict[str, int]:
    return {s.value: 0 for s in Status}


def unsupported_reasons(cases: Iterable[CaseResult]) -> list[dict[str, Any]]:
    """Unsupported cases grouped by reason code and raw reason, most frequent first."""
    groups: dict[tuple[str, str | None], int] = {}
    for case in cases:
        if (code := case.unsupported_code()) is not None:
            groups[(code, case.reason)] = groups.get((code, case.reason), 0) + 1
    rows = sorted(groups.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1] or ""))
    return [{"code": code, "reason": reason, "count": n} for (code, reason), n in rows]


@dataclass(frozen=True)
class CheckStats:
    """How one check fared over a set of cases (worst status over realistic strategies per case)."""

    check: str
    counts: Mapping[str, int]

    @property
    def applied(self) -> int:
        """Cases the check produced a verdict for."""
        return sum(self.counts[s.value] for s in COUNTED)

    @property
    def pass_rate(self) -> float | None:
        """Strict passes / applied, or None when the check never applied."""
        return self.counts[Status.PASS.value] / self.applied if self.applied else None


def check_stats(cases: Iterable[CaseResult], synthetic: Collection[str] = ()) -> tuple[CheckStats, ...]:
    """Per-check counts over supported cases; checks that never applied are omitted."""
    counts: dict[str, dict[str, int]] = {}
    for case in cases:
        if case.status is Status.UNSUPPORTED:
            continue
        per_check: dict[str, list[Status]] = {}
        for c in case.checks:
            if is_realistic(c.strategy, synthetic):
                per_check.setdefault(c.check, []).append(c.status)
        for name, statuses in per_check.items():
            counted = [s for s in statuses if s is not Status.UNSUPPORTED]
            status = worst_status(counted) if counted else Status.UNSUPPORTED
            counts.setdefault(name, _empty_counts())[status.value] += 1
    order = {name: i for i, name in enumerate(CHECKS)}
    names = sorted(counts, key=lambda n: (order.get(n, len(order)), n))
    return tuple(CheckStats(n, counts[n]) for n in names if sum(counts[n][s.value] for s in COUNTED))


@dataclass(frozen=True)
class Cell:
    """One (family, engine@version) cell."""

    family: str
    engine: str
    engine_version: str
    counts: dict[str, int]
    """Cases per status, without disputed ones."""
    status: Status
    """Headline status: worst over supported cases, or UNSUPPORTED if none or if ``withheld``."""
    run_at: str
    cases: tuple[CaseResult, ...] = ()
    checks: tuple[CheckStats, ...] = ()
    stress_failures: int = 0
    """Cases whose synthetic strategies failed; never part of ``status``."""
    synthetic: tuple[str, ...] = ()
    """The run's synthetic strategies (never counted)."""
    disputes: tuple[Dispute, ...] = ()
    """Disputes that apply to this engine version."""
    disputed: Mapping[str, Any] | None = None
    """The cell's ``disputed`` object in ``matrix.json``, or None."""

    def disputes_for(self, case: CaseResult, model: str | None = None, reference: str | None = None) -> list[Dispute]:
        """Why this case's verdict is disputed, for ``model``'s row when one is given; empty if it is not."""
        if case_status(case, self.synthetic) not in SCORED:
            return []
        return [d for d in self.disputes if d.covers(case.fixture_id, model, reference)]

    @property
    def withheld(self) -> bool:
        """True when the disputed cases would change the headline, so there is none."""
        return self.disputed is not None and bool(self.disputed["headline_withheld"])

    @property
    def disputed_cases(self) -> int:
        return sum(self.disputed["counts"].values()) if self.disputed else 0

    @property
    def supported(self) -> int:
        return sum(self.counts[s.value] for s in COUNTED)

    @property
    def pass_rate(self) -> float | None:
        """Strict passes / supported cases, or None when nothing was supported or the headline is withheld."""
        return self.counts[Status.PASS.value] / self.supported if self.supported and not self.withheld else None

    @property
    def multi_token_synthetic(self) -> tuple[str, ...]:
        """Synthetic strategies other than ``char:*`` (multi-token deltas the engine never sends)."""
        return tuple(s for s in self.synthetic if not s.startswith("char:"))

    @property
    def weak_checks(self) -> tuple[CheckStats, ...]:
        """Checks that did not strictly pass on every applicable case."""
        return tuple(c for c in self.checks if c.counts[Status.PASS.value] < c.applied)


def tally(
    cases: Iterable[CaseResult], synthetic: Collection[str], disputes_of: Callable[[CaseResult], list[Dispute]]
) -> tuple[dict[str, int], Status, dict[str, Any] | None]:
    """``(counts, status, disputed)``: undisputed cases per status, their headline, and what was left out."""
    counts = _empty_counts()
    disputed: list[tuple[Status, list[Dispute]]] = []
    for case in cases:
        status = case_status(case, synthetic)
        if disputes := disputes_of(case):
            disputed.append((status, disputes))
        else:
            counts[status.value] += 1
    status, withheld = headline([s for s in COUNTED if counts[s.value]], [s for s, _ in disputed])
    return counts, status, dispute_summary(disputed, withheld)


def build_cell(family: str, run: RunResults, disputes: Sequence[Dispute] = ()) -> Cell:
    """Aggregate one family's cases of one run."""
    cases = tuple(c for c in run.cases if c.family == family)
    syn = run.run.synthetic_strategies
    cell = Cell(
        family=family,
        engine=run.engine.name,
        engine_version=run.engine.version,
        counts=_empty_counts(),
        status=Status.UNSUPPORTED,
        run_at=run.run.finished_at,
        cases=cases,
        synthetic=tuple(syn),
        disputes=tuple(d for d in disputes if d.applies_to(run.engine.name, run.engine.version)),
    )
    counts, status, disputed = tally(cases, syn, cell.disputes_for)
    counted = [c for c in cases if not cell.disputes_for(c)]
    stress = sum(
        1
        for c in counted
        if any(not is_realistic(k.strategy, syn) and k.status in (Status.FAIL, Status.ERROR) for k in c.checks)
    )
    return replace(
        cell,
        counts=counts,
        status=status,
        disputed=disputed,
        checks=check_stats(counted, syn),
        stress_failures=stress,
    )


@dataclass(frozen=True)
class Matrix:
    families: tuple[str, ...]
    engines: tuple[tuple[str, str], ...]
    """(engine, version) columns, sorted."""
    cells: tuple[Cell, ...]
    runs: tuple[RunResults, ...] = ()
    """The run behind each column, aligned with ``engines``."""
    ignored: tuple[RunResults, ...] = ()
    """Runs newer than their column's run, left out because that one covers more."""

    def cell(self, family: str, engine: str, version: str) -> Cell | None:
        return next(
            (c for c in self.cells if c.family == family and c.engine == engine and c.engine_version == version),
            None,
        )

    def run_for(self, engine: str, version: str) -> RunResults | None:
        return next((r for r in self.runs if (r.engine.name, r.engine.version) == (engine, version)), None)


def _natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Sort ``0.9.1`` before ``0.10.0``; numbers sort before words."""
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", text) if p)


def _parse_time(ts: str) -> datetime:
    """Parse an ISO 8601 timestamp (``Z`` allowed on Python 3.10); unparsable sorts first."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _covers(run: RunResults, other: RunResults) -> bool:
    """True when ``run`` replayed every fixture and every strategy that ``other`` did."""
    fixtures, others = ({c.fixture_id for c in r.cases} for r in (run, other))
    return fixtures >= others and set(run.run.strategies) >= set(other.run.strategies)


def _select_run(runs: Sequence[RunResults]) -> tuple[RunResults, list[RunResults]]:
    """The newest of one engine@version's runs that covers all the others, and the newer runs it beats."""
    by_time = sorted(runs, key=lambda r: _parse_time(r.run.finished_at))
    for i in reversed(range(len(by_time))):
        if all(_covers(by_time[i], other) for other in by_time):
            return by_time[i], by_time[i + 1 :]
    found = ", ".join(f"{r.run.finished_at} ({len(r.cases)} cases)" for r in by_time)
    raise ValueError(
        f"{runs[0].engine.name} {runs[0].engine.version} has runs that cover different fixtures or strategies, "
        f"and showing one would hide the others: finished {found}; replay everything in one run, "
        "or move the files you do not want out of the results directory"
    )


def build_matrix(runs: Sequence[RunResults], disputes: Sequence[Dispute] = ()) -> Matrix:
    """Aggregate runs into a Matrix, with one run per engine@version.

    That is the latest run, unless an earlier one covers fixtures or strategies
    that it does not. Then the latest run that covers all the others is used,
    and the newer ones are listed in ``Matrix.ignored``.

    Cases covered by ``disputes`` are left out of every status, count and rate.
    Without any, the matrix counts what the runs recorded.

    Raises ``ValueError`` when no run of an engine@version covers all the others,
    and when release and development runs share an engine@version: one must not
    stand in for the other. An unknown track (older reports) conflicts with neither.
    """
    tracks: dict[tuple[str, str], set[str]] = {}
    for run in runs:
        if run.run.track is not None:
            tracks.setdefault((run.engine.name, run.engine.version), set()).add(run.run.track)
    if mixed := sorted(f"{n} {v}" for (n, v), t in tracks.items() if len(t) > 1):
        raise ValueError(f"release and development runs share a version ({', '.join(mixed)}); build them separately")
    by_version: dict[tuple[str, str], list[RunResults]] = {}
    for run in runs:
        by_version.setdefault((run.engine.name, run.engine.version), []).append(run)
    engines = tuple(sorted(by_version, key=lambda k: (k[0], _natural_key(k[1]))))
    selected = [_select_run(by_version[k]) for k in engines]
    chosen = tuple(run for run, _ in selected)
    families = tuple(sorted({c.family for r in chosen for c in r.cases}))
    cells = tuple(
        build_cell(fam, run, disputes) for fam in families for run in chosen if any(c.family == fam for c in run.cases)
    )
    ignored = tuple(run for _, newer in selected for run in newer)
    return Matrix(families=families, engines=engines, cells=cells, runs=chosen, ignored=ignored)


# --------------------------------------------------------------------------- loading


def results_files(results_dir: Path) -> list[Path]:
    """Results files in ``results_dir``: ``*.json`` and gzipped ``*.json.gz`` (committed snapshots)."""
    if not results_dir.is_dir():
        return []
    return sorted([*results_dir.glob("*.json"), *results_dir.glob("*.json.gz")], key=lambda p: p.name)


def no_results_hint(results_dir: Path) -> str:
    """Why ``results_dir`` has nothing to render, with the likely fix."""
    dated = sorted(p for p in results_dir.glob("????-??-??") if results_files(p))
    hint = f"; did you mean --results {dated[-1]}?" if dated else "; run `canitoolcall run --engine ...` first"
    return f"no results files (*.json, *.json.gz) in {results_dir}{hint}"


def read_results_text(path: Path) -> str:
    """Text of a results file, transparently decompressing ``*.json.gz``."""
    if path.name.endswith(".gz"):
        import gzip

        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


def _data_name(path: Path) -> str:
    """Published name of a results file under ``data/`` (always plain JSON)."""
    return path.name[: -len(".gz")] if path.name.endswith(".gz") else path.name


def load_results_file(path: Path) -> RunResults:
    """Load and schema-check one ``*.json`` / ``*.json.gz`` results file.

    Raises ``ValueError`` naming the file for anything that is not a valid results file.
    """
    import jsonschema  # lazy: the main env has it; engine venvs never import this module

    schema = json.loads((spec_dir() / "results.schema.json").read_text(encoding="utf-8"))
    return _load_run(path, jsonschema.Draft202012Validator(schema))


def _load_run(path: Path, validator: Any) -> RunResults:
    try:
        data = json.loads(read_results_text(path))
    except OSError as e:
        raise ValueError(f"{path}: cannot read: {e.strerror or e}") from e
    except (json.JSONDecodeError, EOFError) as e:
        raise ValueError(f"{path}: invalid JSON: {e}") from e
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        first = errors[0]
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        raise ValueError(f"{path}: not a valid results file: {first.json_path}: {first.message}{more}")
    try:
        return RunResults.from_dict(data)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from e


def load_results(results_dir: Path) -> list[RunResults]:
    """Load and schema-check every ``*.json`` / ``*.json.gz`` in ``results_dir``.

    Raises ``FileNotFoundError`` if the directory does not exist, and
    ``ValueError`` naming the file for anything that is not a valid results file.
    """
    import jsonschema  # lazy, as above

    if not results_dir.is_dir():
        raise FileNotFoundError(f"results directory {results_dir} does not exist")
    schema = json.loads((spec_dir() / "results.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [_load_run(path, validator) for path in results_files(results_dir)]


# --------------------------------------------------------------------------- drill-down views


@dataclass(frozen=True)
class Outcome:
    """One distinct parse, and the strategies that produced it."""

    strategies: tuple[str, ...]
    observed_json: str
    diff: tuple[tuple[str, str], ...]
    """``(css_class, line)`` pairs of a unified diff expected -> observed; empty if equal or no expectation."""
    matches_expected: bool | None = None
    """Strict match with the fixture's ``expected``; None when there is no expectation to compare with."""


@dataclass(frozen=True)
class FixtureContext:
    """The fixture as found in the corpus at build time."""

    source: str | None
    line: int | None
    raw_output: str
    expected_json: str | None
    expected_error: str | None
    provenance_url: str | None
    """Link target: set only for http(s) URLs."""
    provenance_text: str
    """The source URL as recorded, shown as text."""
    provenance_kind: str
    record_jsonl: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class CaseView:
    fixture_id: str
    anchor: str
    status: Status
    failing: tuple[CheckResult, ...]
    stress: tuple[CheckResult, ...]
    outcomes: tuple[Outcome, ...]
    parser_config_json: str | None
    harness_error: str | None
    reason: str | None
    reason_code: str | None
    skipped: Mapping[str, str]
    repro: str
    fixture: FixtureContext | None


def _normalize_empty(value: str | None) -> str | None:
    return value or None


def _observed_view(result: ParseResult) -> dict[str, Any]:
    """An observed parse in the same shape as ``expected`` (strict: ``""`` shown as null)."""
    calls: list[dict[str, Any]] = []
    for tc in result.tool_calls:
        try:
            args: Any = tc.arguments()
        except json.JSONDecodeError:
            args = {"<arguments_raw, not valid JSON>": tc.arguments_raw}
        calls.append({"name": tc.name, "arguments": args})
    out: dict[str, Any] = {
        "content": _normalize_empty(result.content),
        "reasoning_content": _normalize_empty(result.reasoning_content),
        "tool_calls": calls,
    }
    if result.exception is not None:
        out["exception"] = result.exception
    return out


def _expected_view(fx: Fixture) -> dict[str, Any] | None:
    if fx.expected is None:
        return None
    return {
        "content": fx.expected.content,
        "reasoning_content": fx.expected.reasoning_content,
        "tool_calls": [{"name": tc.name, "arguments": dict(tc.arguments)} for tc in fx.expected.tool_calls],
    }


def _pretty(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _diff(expected: str, observed: str) -> tuple[tuple[str, str], ...]:
    if expected == observed:
        return ()
    lines = difflib.unified_diff(expected.splitlines(), observed.splitlines(), "expected", "observed", lineterm="", n=2)
    out: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith(("---", "+++")):
            cls = "meta"
        elif line.startswith("@@"):
            cls = "hunk"
        elif line.startswith("+"):
            cls = "add"
        elif line.startswith("-"):
            cls = "del"
        else:
            cls = "ctx"
        out.append((cls, line))
    return tuple(out)


def _outcomes(case: CaseResult, fx: Fixture | None) -> tuple[Outcome, ...]:
    """Group identical observed parses; failing strategies first."""
    if case.observed is None:
        return ()
    parses: list[tuple[str, ParseResult]] = [("nonstream", case.observed.nonstream), *case.observed.streams.items()]
    groups: dict[str, list[str]] = {}
    for strategy, result in parses:
        groups.setdefault(_pretty(_observed_view(result)), []).append(strategy)
    expected = _expected_view(fx) if fx is not None else None
    expected_json = _pretty(expected) if expected is not None else None
    failing = {c.strategy for c in case.checks if c.status in (Status.FAIL, Status.ERROR)}
    outcomes = [
        Outcome(
            tuple(strats),
            obs,
            _diff(expected_json, obs) if expected_json is not None else (),
            obs == expected_json if expected_json is not None else None,
        )
        for obs, strats in groups.items()
    ]
    outcomes.sort(key=lambda o: not failing.intersection(o.strategies))
    return tuple(outcomes)


def _rel_source(fx: Fixture, fixtures_dir: Path | None) -> str | None:
    if fx.source is None:
        return None
    if fixtures_dir is not None:
        try:
            return (Path(fixtures_dir.name) / fx.source.resolve().relative_to(fixtures_dir.resolve())).as_posix()
        except ValueError:
            pass
    return fx.source.as_posix()


def repro_command(case: CaseResult, engine: str, source: str | None, synthetic: Collection[str] = ()) -> str:
    """A minimal command that replays just this fixture (``--id``) with the failing strategies.

    It writes to its own directory: ``results/`` is what ``canitoolcall matrix`` reads.
    Every interpolated value is shell-quoted: results files are untrusted input.
    """
    strategies = sorted(
        {
            c.strategy
            for c in case.checks
            if c.status in (Status.FAIL, Status.ERROR, Status.SOFT_PASS)
            and c.strategy not in ("nonstream", "*")  # "*" is split_invariance's summary row
            and is_realistic(c.strategy, synthetic)
        }
    ) or ["token" if "one" in synthetic else "one"]
    q = shlex.quote
    target = f"--fixtures {q(source)}" if source else f"--family {q(case.family)}"
    flags = " ".join(f"--strategy {q(s)}" for s in strategies)
    return (
        f"uv run canitoolcall run --engine {q(engine)} {target} --id {q(case.fixture_id)} {flags} "
        "--observed all --out results/repro"
    )


def _http_url(url: str) -> str | None:
    """``url`` if it is an absolute http(s) URL, else None (never render javascript: etc. as a link)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return url if parts.scheme in ("http", "https") and parts.netloc else None


def _fixture_context(fx: Fixture, fixtures_dir: Path | None) -> FixtureContext:
    expected = _expected_view(fx)
    err = fx.expected_error
    return FixtureContext(
        source=_rel_source(fx, fixtures_dir),
        line=fx.line,
        raw_output=fx.raw_output,
        expected_json=_pretty(expected) if expected is not None else None,
        expected_error=f"{err.reason} (accept: {', '.join(err.accept)})" if err is not None else None,
        provenance_url=_http_url(fx.provenance.source_url),
        provenance_text=fx.provenance.source_url,
        provenance_kind=fx.provenance.kind,
        record_jsonl=json.dumps(fx.to_dict(), ensure_ascii=False),
        tags=fx.tags,
    )


def skipped_summary(cases: Iterable[CaseResult]) -> dict[str, tuple[int, str]]:
    """``strategy -> (number of cases, first reason)`` for strategies the worker could not run."""
    out: dict[str, tuple[int, str]] = {}
    for case in cases:
        for strategy, reason in case.skipped_strategies.items():
            n, first = out.get(strategy, (0, reason))
            out[strategy] = (n + 1, first)
    return dict(sorted(out.items()))


def anchor_for(fixture_id: str) -> str:
    return "f-" + re.sub(r"[^A-Za-z0-9_-]", "-", fixture_id)


def case_view(
    case: CaseResult,
    engine: str,
    fixtures: Mapping[str, Fixture],
    fixtures_dir: Path | None,
    synthetic: Collection[str] = (),
) -> CaseView:
    fx = fixtures.get(case.fixture_id)
    source = _rel_source(fx, fixtures_dir) if fx is not None else None
    return CaseView(
        fixture_id=case.fixture_id,
        anchor=anchor_for(case.fixture_id),
        status=case_status(case, synthetic),
        failing=tuple(c for c in case.checks if is_realistic(c.strategy, synthetic) and c.status is not Status.PASS),
        stress=tuple(c for c in case.checks if not is_realistic(c.strategy, synthetic) and c.status is not Status.PASS),
        outcomes=_outcomes(case, fx),
        parser_config_json=_pretty(dict(case.parser_config)) if case.parser_config is not None else None,
        harness_error=case.harness_error,
        reason=case.reason,
        reason_code=case.unsupported_code(),
        skipped=dict(case.skipped_strategies),
        repro=repro_command(case, engine, source, synthetic),
        fixture=_fixture_context(fx, fixtures_dir) if fx is not None else None,
    )


# --------------------------------------------------------------------------- rendering


def default_templates_dir() -> Path:
    """``site/templates`` in a checkout, else the copy shipped in the wheel."""
    root = repo_root()
    if root is not None and (root / "site" / "templates").is_dir():
        return root / "site" / "templates"
    return Path(__file__).resolve().parent / "_data" / "templates"


def default_spec_dir() -> Path:
    """``spec`` in a checkout, else the copy shipped in the wheel."""
    root = repo_root()
    if root is not None and (root / "spec").is_dir():
        return root / "spec"
    return Path(__file__).resolve().parent / "_data" / "spec"


def _safe(part: str) -> str:
    """A path segment that is safe on every filesystem and in URLs."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", part).lstrip(".") or "_"


def cell_path(engine: str, version: str, family: str) -> str:
    """Site-relative path of a cell page."""
    return f"cells/{_safe(engine)}/{_safe(version)}/{_safe(family)}.html"


def model_slug(model: str) -> str:
    """Keep a readable slug and distinguish IDs that collide after sanitizing or case folding."""
    return f"{_safe(model)[:96]}-{hashlib.sha256(model.encode('utf-8')).hexdigest()[:12]}"


def model_path(engine: str, version: str, family: str, model: str) -> str:
    """Site-relative path of a model page."""
    return f"models/{_safe(engine)}/{_safe(version)}/{_safe(family)}/{model_slug(model)}.html"


_MODEL_MARKER = "<!-- CanIToolCall model evidence -->"


def _prune_model_pages(out_dir: Path, current: set[Path]) -> None:
    """A rebuild may withdraw evidence. Retire only pages generated here, never user files."""
    root = out_dir / "models"
    if root.is_symlink():
        return
    for old in root.rglob("*.html"):
        if old in current or old.is_symlink() or not old.is_file():
            continue
        if not re.fullmatch(r"[a-zA-Z0-9._-]+-[0-9a-f]{12}\.html", old.name):
            continue
        if old.resolve() != out_dir.resolve() / old.relative_to(out_dir):
            continue
        with old.open("rb") as source:
            generated = source.read(len(_MODEL_MARKER)) == _MODEL_MARKER.encode()
        if generated:
            old.unlink()


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    pct = value * 100
    if 99.5 <= pct < 100:  # never round a failure up to 100 %
        return ">99%"
    return f"{pct:.0f}%"


def _date(ts: str) -> str:
    return ts[:10]


def _ticks(text: str) -> Any:
    """``text`` escaped for HTML, with `backticks` as code."""
    from markupsafe import Markup, escape

    return Markup(re.sub(r"`([^`]+)`", r"<code>\1</code>", str(escape(text))))


def _plain_family(name: str) -> str:
    """A family's name without its notation: ``Gemma 4 (<|tool_call>...)`` is ``Gemma 4``."""
    return name.split(" (")[0].removesuffix(" tool calls")


@dataclass
class _Corpus:
    fixtures: dict[str, Fixture] = field(default_factory=dict)
    families: dict[str, Family] = field(default_factory=dict)
    aliases: list[dict[str, str]] = field(default_factory=list)
    root: Path | None = None
    note: str | None = None


def _load_corpus(fixtures_dir: Path | None) -> _Corpus:
    root = fixtures_dir if fixtures_dir is not None else default_fixtures_dir()
    # Notes are published: name the corpus directory only, never an absolute local path.
    if not root.is_dir():
        return _Corpus(note=f"fixture corpus {root.name!r} not found; raw outputs are not shown")
    try:
        fixtures = {f.id: f for f in load_fixtures([root])}
        families = load_families(root)
        table = root / "aliases.json"
        aliases = json.loads(table.read_text(encoding="utf-8"))["aliases"] if table.is_file() else []
    except (OSError, ValueError, KeyError, TypeError) as e:
        detail = type(e).__name__ if isinstance(e, OSError) else str(e).replace(str(root.resolve()), root.name)
        return _Corpus(
            root=root, note=f"could not read the fixture corpus {root.name!r} ({detail}); raw outputs are not shown"
        )
    return _Corpus(fixtures=fixtures, families=families, aliases=aliases, root=root)


def _digest_matches(run: RunResults, corpus: _Corpus) -> bool:
    """Check the complete run selection, including unsupported cases, across all families."""
    ids = {c.fixture_id for c in run.cases}
    if not ids or len(ids) != len(run.cases) or not ids <= corpus.fixtures.keys():
        return False
    if any(corpus.fixtures[c.fixture_id].family != c.family for c in run.cases):
        return False
    return fixtures_digest(corpus.fixtures[i] for i in ids) == run.run.fixtures_digest


def _environment(templates_dir: Path) -> jinja2.Environment:
    import jinja2

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(templates_dir)),
        autoescape=True,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters["pct"] = _pct
    env.filters["date"] = _date
    env.filters["label"] = lambda s: STATUS_LABELS[Status(s).value]
    env.filters["icon"] = lambda s: STATUS_ICONS[Status(s).value]
    env.filters["sv"] = lambda s: Status(s).value
    env.filters["engine"] = lambda name: ENGINE_TITLES.get(name, name)
    env.filters["plain"] = _plain_family
    env.filters["ticks"] = _ticks
    env.filters["thread"] = lambda url: re.sub(r".*/([^/]+)/(?:issues|pull)/(\d+)$", r"\1#\2", url)
    env.filters["short"] = lambda s, n=12: (s or "")[:n]
    env.filters["pretty"] = lambda v: _pretty(dict(v) if isinstance(v, Mapping) else v)
    return env


MATRIX_SCHEMA_VERSION = "1.6"
"""``matrix.json`` schema version (``MAJOR.MINOR``, see ``spec/README.md``)."""

ALIAS_FIELDS = (
    "repo",
    "revision",
    "model",
    "model_revision",
    "basis",
    "template_sha256",
    "tokenizer_sha256",
    "tokenizer_config_sha256",
)
"""Fields of one ``aliases`` row, written by ``scripts/fixtures/aliases.py``."""
MAX_FAILING = 20
"""Most fixture IDs a model row lists in ``failing_fixtures``; ``counts.fail`` has the total."""


# --------------------------------------------------------------------------- freshness

STALE_AFTER_HOURS = 72
"""Evidence older than this is ``stale``.

The nightly starts at 03:17 UTC, replays for up to two hours and deploys
afterwards, and GitHub may start a scheduled run hours late. Healthy
evidence is therefore up to about 30 hours old, and up to about 54 hours
old after one failed or skipped night. 72 hours lets one bad night pass
(the failed attempt is shown on its own) and marks an engine stale once a
second consecutive night brings no new evidence.
"""

ATTEMPT_OUTCOMES: tuple[str, ...] = ("published", "withheld", "failed", "unavailable")
"""What a nightly attempt did for one engine (spec/README.md, "Freshness and attempts")."""

_ENGINE_NAME = re.compile(r"[a-z0-9_]+")
DATA_PATH = re.compile(r"data/[A-Za-z0-9._-]+\.json")
"""A published results file path that ``engines[].data`` may name (others are left out)."""


@dataclass(frozen=True)
class Attempt:
    """The latest nightly attempt, as recorded by ``scripts/validate_nightly.py --attempt-out``."""

    at: str
    outcomes: Mapping[str, str]
    url: str | None = None


def load_attempt(path: Path) -> Attempt:
    """Read an attempt record; raises ``ValueError`` naming the problem."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: cannot read attempt record: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: attempt record is not an object")
    at, engines, url = data.get("attempted_at"), data.get("engines"), data.get("url")
    if not isinstance(at, str) or _parse_time(at).year == 1:
        raise ValueError(f"{path}: attempted_at must be an ISO 8601 time")
    if not isinstance(engines, dict) or not engines:
        raise ValueError(f"{path}: engines must be a nonempty object")
    for name, outcome in engines.items():
        if not _ENGINE_NAME.fullmatch(name) or outcome not in ATTEMPT_OUTCOMES:
            raise ValueError(f"{path}: invalid attempt outcome {name!r}: {outcome!r}")
    if url is not None and (not isinstance(url, str) or _http_url(url) is None):
        raise ValueError(f"{path}: url must be an http(s) URL")
    return Attempt(at, dict(sorted(engines.items())), url)


def newest_test_times(entries: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``engine -> newest finished_at`` over ``(engine, finished_at)`` pairs: when each engine was last tested."""
    out: dict[str, str] = {}
    for name, finished in entries:
        if name not in out or _parse_time(finished) > _parse_time(out[name]):
            out[name] = finished
    return out


def freshness_status(last_tested: str | None, at: datetime, stale_after_hours: float = STALE_AFTER_HOURS) -> str:
    """``fresh``, ``stale`` (evidence older than the threshold at ``at``) or ``unavailable`` (no evidence)."""
    if last_tested is None:
        return "unavailable"
    return "stale" if at - _parse_time(last_tested) > timedelta(hours=stale_after_hours) else "fresh"


def engine_freshness(runs: Iterable[RunResults], attempt: Attempt | None, at: datetime) -> dict[str, dict[str, Any]]:
    """Per engine: status at ``at``, last tested and last attempted times, and the last attempt's outcome.

    ``last_tested_at`` comes only from results files, so an attempt can never refresh it.
    """
    tested = newest_test_times((r.engine.name, r.run.finished_at) for r in runs)
    attempted = attempt.outcomes if attempt is not None else {}
    return {
        name: {
            "status": freshness_status(tested.get(name), at),
            "last_tested_at": tested.get(name),
            "last_attempted_at": attempt.at if attempt is not None and name in attempted else None,
            "last_attempt": attempted.get(name),
        }
        for name in sorted(tested.keys() | attempted.keys())
    }


def _check_attempt(attempt: Attempt, runs: Iterable[RunResults]) -> None:
    """An attempt record must agree with the evidence it is published with."""
    tested = newest_test_times((r.engine.name, r.run.finished_at) for r in runs)
    for name, outcome in attempt.outcomes.items():
        if outcome == "published" and name not in tested:
            raise ValueError(f"attempt says {name} was published, but the results have no {name} run")
        if name in tested and _parse_time(tested[name]) > _parse_time(attempt.at):
            raise ValueError(f"the {name} results are newer than the attempt record ({attempt.at})")


def _utc_iso(at: datetime) -> str:
    return at.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _family_info(corpus: _Corpus) -> dict[str, Any]:
    """Display name and model repos per family, so ``lookup`` can resolve model names."""
    info: dict[str, Any] = {}
    for slug, fam in sorted(corpus.families.items()):
        models = {m.repo for m in fam.reference_models}
        models.update(m for fx in corpus.fixtures.values() if fx.family == slug for m in fx.models)
        info[slug] = {"name": fam.name, "models": sorted(models)}
    return info


def _evidence_basis(direct: Mapping[str, int], shared: Mapping[str, int]) -> str:
    """Only completed conformance verdicts are evidence about a parser."""
    has_direct = any(direct[s.value] for s in SCORED)
    has_shared = any(shared[s.value] for s in SCORED)
    if has_direct and has_shared:
        return "mixed"
    if has_direct:
        return "direct"
    return "shared" if has_shared else "unscored"


def _per_model(
    cell: Cell, fixture_models: Mapping[str, Sequence[str]], findings: Sequence[Finding]
) -> dict[str, Any] | None:
    """Status, counts and pass rate per model repo, from each case's fixture ``models``.

    Omit the whole cell's breakdown if any fixture lacks model metadata.
    """
    if not cell.cases or any(not fixture_models.get(c.fixture_id) for c in cell.cases):
        return None
    by_model: dict[str, list[CaseResult]] = {}
    for case in cell.cases:
        for model in fixture_models[case.fixture_id]:
            by_model.setdefault(model, []).append(case)
    out: dict[str, Any] = {}
    for model, cases in sorted(by_model.items()):
        direct, shared = _empty_counts(), _empty_counts()
        references: set[str] = set()
        for case in cases:
            reference = fixture_models[case.fixture_id][0]
            references.add(reference)
            if not cell.disputes_for(case, model, reference):
                bucket = direct if model == reference else shared
                bucket[case_status(case, cell.synthetic).value] += 1

        def disputes_of(case: CaseResult, model: str = model) -> list[Dispute]:
            return cell.disputes_for(case, model, fixture_models[case.fixture_id][0])

        counts, status, disputed = tally(cases, cell.synthetic, disputes_of)
        failing = [c.fixture_id for c in cases if case_status(c, cell.synthetic) is Status.FAIL and not disputes_of(c)]
        total = sum(counts[s.value] for s in COUNTED)
        withheld = disputed is not None and disputed["headline_withheld"]
        out[model] = {
            "page": model_path(cell.engine, cell.engine_version, cell.family, model),
            "status": status.value,
            "counts": counts,
            "pass_rate": counts[Status.PASS.value] / total if total and not withheld else None,
            "unsupported_reasons": unsupported_reasons(cases),
            "failing_fixtures": sorted(failing)[:MAX_FAILING],
            "findings": matching(findings, cell.engine, failing),
            **({"disputed": disputed} if disputed else {}),
            "evidence": {
                "basis": _evidence_basis(direct, shared),
                "reference_models": sorted(references),
                "direct": direct,
                "shared": shared,
            },
        }
    return out


def _fails(cell: Cell, case: CaseResult) -> bool:
    return case_status(case, cell.synthetic) is Status.FAIL and not cell.disputes_for(case)


def finding_results(
    finding: Finding, matrix: Matrix, verified_runs: Collection[tuple[str, str]]
) -> dict[str, list[dict[str, Any]]]:
    """Where a finding's fixtures fail and pass now, one row per engine version.

    Groups: ``fails`` (an engine with a confirmed cause), ``other`` (another engine that fails a fixture,
    so the cause may differ), ``passes`` (every case with a verdict passes) and ``unknown`` (no verdict).
    Runs whose fixtures do not match the corpus are left out.
    """
    groups: dict[str, list[dict[str, Any]]] = {"fails": [], "other": [], "passes": [], "unknown": []}
    for run in matrix.runs:
        key = (run.engine.name, run.engine.version)
        if key not in verified_runs:
            continue
        failing, passing = [], []
        disputed, stream_only = 0, True
        for cell in matrix.cells:
            if (cell.engine, cell.engine_version) != key:
                continue
            page = cell_path(cell.engine, cell.engine_version, cell.family)
            for case in cell.cases:
                if case.fixture_id not in finding.fixtures:
                    continue
                link = {"id": case.fixture_id, "href": f"{page}#{anchor_for(case.fixture_id)}"}
                if cell.disputes_for(case):
                    disputed += 1
                elif _fails(cell, case):
                    failing.append(link)
                    if any(c.strategy == "nonstream" and c.status is Status.FAIL for c in case.checks):
                        stream_only = False
                elif case_status(case, cell.synthetic) in SCORED:
                    passing.append(link)
        group = ("fails" if key[0] in finding.causes else "other") if failing else "passes" if passing else "unknown"
        groups[group].append(
            {
                "engine": key[0],
                "version": key[1],
                "run_at": run.run.finished_at,
                "failing": failing,
                "passing": passing,
                "disputed": disputed,
                "stream_only": bool(failing) and stream_only,
            }
        )
    return groups


def _version_date(run: RunResults) -> dict[str, str] | None:
    """When the tested engine version came out, if we recorded it."""
    known = version_date(run.engine.name, run.engine.version)
    return {"kind": known[0], "date": known[1]} if known else None


def matrix_json(
    matrix: Matrix,
    family_info: Mapping[str, Any] | None = None,
    fixture_models: Mapping[str, Sequence[str]] | None = None,
    *,
    aliases: Sequence[Mapping[str, str]] = (),
    findings: Sequence[Finding] = (),
    verified_runs: Collection[tuple[str, str]] = (),
    data_files: Mapping[tuple[str, str], str] | None = None,
    attempt: Attempt | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """The aggregated grid as plain JSON (written to ``matrix.json``).

    ``fixture_models`` maps fixture ids to their ``models``. IDs alone cannot
    verify attribution. Only include (engine, version) in ``verified_runs``
    when the selected fixtures match the digest of that column's run.
    ``data_files`` maps (engine, version) to the published results file.
    ``generated_at`` (default: now) is the build time that ``freshness`` is judged at.
    """
    at = generated_at or datetime.now(timezone.utc)
    files = data_files or {}

    def attribution(cell: Cell) -> dict[str, Any]:
        verified = (cell.engine, cell.engine_version) in verified_runs
        result: dict[str, Any] = {"fixtures_digest_matches": verified}
        if verified:
            failing = [c.fixture_id for c in cell.cases if _fails(cell, c)]
            result["findings"] = matching(findings, cell.engine, failing)
        if verified and (models := _per_model(cell, fixture_models or {}, findings)):
            result["models"] = models
        return result

    return {
        "schema_version": MATRIX_SCHEMA_VERSION,
        "canitoolcall_version": __version__,
        "generated_at": _utc_iso(at),
        "families": list(matrix.families),
        **({"family_info": dict(family_info)} if family_info else {}),
        **({"aliases": [dict(a) for a in aliases]} if aliases else {}),
        **({"findings": [{"id": f.id, "title": f.title, "page": f.page} for f in findings]} if findings else {}),
        "engines": [
            {
                "name": r.engine.name,
                "version": r.engine.version,
                "commit": r.engine.commit,
                **({"version_date": _version_date(r)} if _version_date(r) else {}),
                "run_started_at": r.run.started_at,
                "run_finished_at": r.run.finished_at,
                **({"data": f} if DATA_PATH.fullmatch(f := files.get((r.engine.name, r.engine.version), "")) else {}),
            }
            for r in matrix.runs
        ],
        "freshness": {
            "stale_after_hours": STALE_AFTER_HOURS,
            **({"attempt_url": attempt.url} if attempt is not None and attempt.url else {}),
            "engines": engine_freshness(matrix.runs, attempt, at),
        },
        "cells": [
            {
                "family": c.family,
                "engine": c.engine,
                "engine_version": c.engine_version,
                "status": c.status.value,
                "counts": c.counts,
                "pass_rate": c.pass_rate,
                "stress_failures": c.stress_failures,
                "checks": {k.check: dict(k.counts) for k in c.checks},
                "unsupported_reasons": unsupported_reasons(c.cases),
                **({"disputed": dict(c.disputed)} if c.disputed else {}),
                "run_at": c.run_at,
                "page": cell_path(c.engine, c.engine_version, c.family),
                **attribution(c),
            }
            for c in matrix.cells
        ],
    }


def _finder_entry(
    model: str,
    cell: Cell,
    row: Mapping[str, Any],
    views: Sequence[CaseView],
    fixtures: Mapping[str, Fixture],
    disputed: Collection[str] = (),
) -> dict[str, Any]:
    """Index verified model pages only. Match their fixture order, attribution and realistic statuses.

    ``disputed`` are the fixture ids left out of the model's counts.
    """
    from canitoolcall.breakdowns import scenario_label

    groups: dict[str, list[CaseView]] = {"": list(views)}
    for view in views:
        groups.setdefault(scenario_label(fixtures[view.fixture_id]), []).append(view)

    scenarios: dict[str, Any] = {}
    for label, group in groups.items():
        direct, shared = _empty_counts(), _empty_counts()
        undisputed = [v for v in group if v.fixture_id not in disputed]
        for view in undisputed:
            bucket = direct if fixtures[view.fixture_id].reference_model == model else shared
            bucket[view.status.value] += 1
        counts = {key: direct[key] + shared[key] for key in direct if direct[key] or shared[key]}
        result: dict[str, Any] = {"counts": counts, "basis": _evidence_basis(direct, shared)}
        left_statuses = [v.status for v in group if v.fixture_id in disputed]
        if left_out := len(left_statuses):
            result["disputed"] = left_out
            result["withheld"] = headline([v.status for v in undisputed if v.status in COUNTED], left_statuses)[1]
        # Failures come before errors, soft passes, unsupported and passing fixtures.
        first = undisputed[0] if undisputed else None
        if first is not None and first.status is not Status.PASS:
            result["example"] = {
                "id": first.fixture_id,
                "anchor": first.anchor,
                "status": first.status.value,
            }
        scenarios[label] = result

    return {
        "engine": cell.engine,
        "pin": cell.engine_version,
        "date": _date(cell.run_at),
        "family": cell.family,
        "cell": cell_path(cell.engine, cell.engine_version, cell.family),
        "page": row["page"],
        "status": row["status"],
        "scenarios": scenarios,
    }


def render_site(
    results_dir: Path,
    out_dir: Path,
    templates_dir: Path | None = None,
    *,
    fixtures_dir: Path | None = None,
    site_url: str | None = None,
    attempt: Attempt | None = None,
    generated_at: datetime | None = None,
    disputes: Sequence[Dispute] | None = None,
    findings: Sequence[Finding] | None = None,
) -> Path:
    """Render the static site; returns the path of ``index.html``.

    ``disputes`` (default: the committed ``disputed.json``) are left out of every headline.
    ``findings`` (default: the committed ``findings.json``) get a page each if the corpus has all their fixtures.

    ``attempt`` is the latest nightly attempt (``--attempts``). It sets only
    when each engine was last attempted and how that went; when it was last
    tested always comes from the results files. ``generated_at`` (default:
    now) is the build time that staleness is judged at.

    ``fixtures_dir`` (default: :func:`default_fixtures_dir`) supplies model
    attribution and drill-down details. A missing corpus does not stop
    the build. Generated badges and model pages are refreshed on each build.

    ``site_url`` is the absolute URL the site is published at. When given,
    pages get canonical, ``og:url`` and ``og:image`` links and a ``sitemap.xml``
    (only pages with a scored or disputed case) and a ``404.html`` for pages of
    retired versions are written; without it the site stays location-independent. (No
    ``robots.txt``: crawlers only read it at a host's root, which a project
    page under a path does not own.)
    """
    # badges -> lookup -> matrix
    from canitoolcall.badges import cell_snippets, model_snippet, newest_versions, write_badges
    from canitoolcall.breakdowns import model_breakdown, split_counts
    from canitoolcall.lookup import _QUANT
    from canitoolcall.mismatch import issue_url, pin

    base_url = _site_base_url(site_url)
    templates_dir = templates_dir or default_templates_dir()
    if not (templates_dir / "index.html").is_file():
        raise FileNotFoundError(f"no site templates in {templates_dir}")
    files = results_files(results_dir)
    runs = load_results(results_dir)
    for path in files:
        if path.name.endswith(".gz") and path.with_name(_data_name(path)) in files:
            raise ValueError(f"{_data_name(path)} and {path.name} in {results_dir} have one published name; rename one")
    matrix = build_matrix(runs, load_disputes() if disputes is None else disputes)
    for path, run in zip(files, runs, strict=True):
        if any(run is r for r in matrix.ignored):
            used = matrix.run_for(run.engine.name, run.engine.version)
            wider = next(p.name for p, r in zip(files, runs, strict=True) if r is used)
            print(
                f"canitoolcall matrix: ignored {path.name}: it is newer, but {wider} covers more cases or strategies",
                file=sys.stderr,
            )
    if attempt is not None:
        _check_attempt(attempt, matrix.runs)
    generated_at = generated_at or datetime.now(timezone.utc)
    corpus = _load_corpus(fixtures_dir)
    env = _environment(templates_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    assets = templates_dir / "assets"
    if assets.is_dir():
        shutil.copytree(assets, out_dir / "assets", dirs_exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(exist_ok=True)
    data_files: dict[tuple[str, str], str] = {}
    for path, run in zip(files, runs, strict=True):
        name = _data_name(path)
        if name == path.name:
            shutil.copyfile(path, data_dir / name)
        else:
            (data_dir / name).write_text(read_results_text(path), encoding="utf-8")
        if matrix.run_for(run.engine.name, run.engine.version) is run:
            data_files[(run.engine.name, run.engine.version)] = f"data/{name}"
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    schema = default_spec_dir() / "matrix.schema.json"
    if schema.is_file():  # published at the schema's $id
        (out_dir / "spec").mkdir(exist_ok=True)
        shutil.copyfile(schema, out_dir / "spec" / "matrix.schema.json")
    fixture_models = {i: fx.models for i, fx in corpus.fixtures.items()}
    shown = [f for f in (load_findings() if findings is None else findings) if corpus.fixtures.keys() >= {*f.fixtures}]
    verified_runs = {(r.engine.name, r.engine.version) for r in matrix.runs if _digest_matches(r, corpus)}
    document = matrix_json(
        matrix,
        _family_info(corpus),
        fixture_models,
        aliases=corpus.aliases,
        findings=shown,
        verified_runs=verified_runs,
        data_files=data_files,
        attempt=attempt,
        generated_at=generated_at,
    )
    (out_dir / "matrix.json").write_text(_pretty(document) + "\n", encoding="utf-8", errors="backslashreplace")
    write_badges(matrix, out_dir, document)

    family_names = {slug: fam.name for slug, fam in corpus.families.items()}
    engine_checks = {
        (r.engine.name, r.engine.version): {
            k.check: k
            for k in check_stats(
                (
                    case
                    for cell in matrix.cells
                    if (cell.engine, cell.engine_version) == (r.engine.name, r.engine.version)
                    for case in cell.cases
                    if not cell.disputes_for(case)
                ),
                r.run.synthetic_strategies,
            )
        }
        for r in matrix.runs
    }
    all_checks = [c for c in CHECKS if any(c in m for m in engine_checks.values())]
    latest = max((r.run.finished_at for r in matrix.runs), key=_parse_time, default=None)
    common = {
        "version": __version__,
        "status_values": [s.value for s in Status],
        "family_names": family_names,
        "site_url": base_url,
        "freshness": document["freshness"],
        "generated_at": document["generated_at"],
        "disputed_url": DISPUTES_DOC,
        "version_dates": {(r.engine.name, r.engine.version): _version_date(r) for r in matrix.runs},
        "findings": {f.id: f for f in shown},
    }

    # Ordinary and recovery counts per cell, where the corpus is the one that was replayed.
    splits = {
        (c.family, c.engine, c.engine_version): split_counts(
            [k for k in c.cases if not c.disputes_for(k)], corpus.fixtures, c.synthetic
        )
        for c in matrix.cells
        if (c.engine, c.engine_version) in verified_runs
    }
    finder: dict[str, list[dict[str, Any]]] = {}
    cell_tpl = env.get_template("cell.html")
    model_pages: set[Path] = set()
    for cell, published in zip(matrix.cells, document["cells"], strict=True):
        models = published.get("models", {})
        cell_run = matrix.run_for(cell.engine, cell.engine_version)
        assert cell_run is not None
        syn = cell_run.run.synthetic_strategies
        disputed = {c.fixture_id: found for c in cell.cases if (found := cell.disputes_for(c))}
        views = [
            case_view(c, cell.engine, corpus.fixtures, corpus.root, syn)
            for c in cell.cases
            if models
            or c.fixture_id in disputed
            or case_status(c, syn) is not Status.PASS
            or any(k.status is not Status.PASS for k in c.checks)
        ]
        order = {Status.FAIL: 0, Status.ERROR: 1, Status.SOFT_PASS: 2, Status.UNSUPPORTED: 3, Status.PASS: 4}
        views.sort(key=lambda v: (order[v.status], v.fixture_id))
        rel = cell_path(cell.engine, cell.engine_version, cell.family)
        commit = cell_run.engine.commit
        facts = {
            "family": cell.family,
            "engine": cell.engine,
            "pin": pin(cell.engine_version, commit),
            "run_date": _date(cell.run_at),
        }
        page_ref = f"{base_url or ''}{rel}"
        mismatch_urls = {
            v.fixture_id: issue_url(
                **facts,
                fixture=v.fixture_id,
                status=_shown_status(v.status, v.fixture_id in disputed),
                scope="fixture",
                page=f"{page_ref}#{v.anchor}",
            )
            for v in views
        }
        page = out_dir / rel
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            cell_tpl.render(
                root="../" * rel.count("/"),
                cell=cell,
                split=splits.get((cell.family, cell.engine, cell.engine_version)),
                run=cell_run,
                views=[v for v in views if v.status is not Status.PASS or v.stress or v.fixture_id in disputed],
                passing=[v for v in views if v.status is Status.PASS and not v.stress and v.fixture_id not in disputed],
                disputed=disputed,
                models=models,
                finding_ids=published.get("findings", []),
                skipped=skipped_summary(cell.cases),
                data_file=data_files.get((cell.engine, cell.engine_version)),
                corpus_note=corpus.note,
                digest_matches=(cell.engine, cell.engine_version) in verified_runs,
                have_corpus=bool(corpus.fixtures),
                badges=cell_snippets(matrix, cell, base_url),
                page_url=f"{base_url}{rel}" if base_url else None,
                mismatch_urls=mismatch_urls,
                **common,
            ),
            encoding="utf-8",
            errors="backslashreplace",  # parser output can hold lone surrogates
        )
        for model, row in models.items():
            # Use exactly the row published in matrix.json for the verdict and totals.
            cases = [c for c in cell.cases if model in fixture_models[c.fixture_id]]
            model_views = [v for v in views if model in fixture_models[v.fixture_id]]
            row_disputed = {
                c.fixture_id: found
                for c in cases
                if (found := cell.disputes_for(c, model, fixture_models[c.fixture_id][0]))
            }
            finder.setdefault(model, []).append(
                _finder_entry(model, cell, row, model_views, corpus.fixtures, row_disputed)
            )
            reasons = {c.reason for c in cases}
            path = out_dir / row["page"]
            if path.resolve() != out_dir.resolve() / row["page"]:
                raise ValueError(f"unexpected symlink in model page path: {row['page']}")
            model_pages.add(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            model_ref = f"{base_url or ''}{row['page']}"
            model_urls = {
                v.fixture_id: issue_url(
                    **facts,
                    fixture=v.fixture_id,
                    model=model,
                    status=_shown_status(v.status, v.fixture_id in row_disputed),
                    scope=_fixture_scope(model, fixture_models[v.fixture_id][0]),
                    page=model_ref,
                )
                for v in model_views
            }
            model_urls[""] = issue_url(
                **facts,
                model=model,
                status=row_status_label(row),
                scope=f"model, {row['evidence']['basis']} evidence",
                page=model_ref,
            )
            undisputed = [c for c in cases if c.fixture_id not in row_disputed]
            path.write_text(
                _MODEL_MARKER
                + "\n"
                + env.get_template("model.html").render(
                    root="../" * row["page"].count("/"),
                    cell=cell,
                    family_page=rel,
                    model=model,
                    row=row,
                    common_reason=next(iter(reasons)) if len(reasons) == 1 else None,
                    split=split_counts(undisputed, corpus.fixtures, syn),
                    breakdown=model_breakdown(undisputed, corpus.fixtures, syn),
                    views=model_views,
                    disputed=row_disputed,
                    fixture_models=fixture_models,
                    badge_snippet=model_snippet(matrix, cell, model, base_url),
                    page_url=f"{base_url}{row['page']}" if base_url else None,
                    mismatch_urls=model_urls,
                    **common,
                ),
                encoding="utf-8",
                errors="backslashreplace",
            )
    index = out_dir / "index.html"
    index.write_text(
        env.get_template("index.html").render(
            root="",
            finder=dict(sorted(finder.items())),
            quant_words=_QUANT.pattern,
            splits=splits,
            matrix=matrix,
            cell_path=cell_path,
            data_files=data_files,
            verified_runs=verified_runs,
            engine_checks=engine_checks,
            all_checks=all_checks,
            latest=latest,
            page_url=base_url,
            **common,
        ),
        encoding="utf-8",
        errors="backslashreplace",
    )

    results = {f.id: finding_results(f, matrix, verified_runs) for f in shown}
    if shown:
        (out_dir / "findings").mkdir(exist_ok=True)
        finding_pages: list[tuple[str, str, dict[str, Any]]] = [
            ("findings.html", "findings/index.html", {"results": results}),
            *(("finding.html", f.page, {"finding": f, "results": results[f.id]}) for f in shown),
        ]
        for template, rel, extra in finding_pages:
            page_url = f"{base_url}{rel}" if base_url else None
            html = env.get_template(template).render(root="../", page_url=page_url, **extra, **common)
            (out_dir / rel).write_text(html, encoding="utf-8")

    _prune_model_pages(out_dir, model_pages)
    if base_url:
        rows = [*document["cells"], *(row for c in document["cells"] for row in c.get("models", {}).values())]
        # A page with no scored and no disputed case stays online, but a search result for it answers nothing.
        pages = [base_url] + [
            base_url + row["page"] for row in rows if row.get("disputed") or any(row["counts"][s.value] for s in SCORED)
        ]
        answered = [f.page for f in shown if any(results[f.id][g] for g in ("fails", "other", "passes"))]
        pages += [base_url + page for page in (["findings/index.html"] if answered else []) + answered]
        (out_dir / "sitemap.xml").write_text(_sitemap(pages, latest), encoding="utf-8")
        _write_not_found(env, out_dir, base_url, document, newest_versions(matrix), common)
    return index


def _write_not_found(
    env: jinja2.Environment,
    out_dir: Path,
    base_url: str,
    document: Mapping[str, Any],
    newest: Mapping[str, str],
    common: Mapping[str, Any],
) -> None:
    """``404.html``, which GitHub Pages serves for any missing path.

    Page paths hold the engine version, so a pin bump retires them. This page finds the same
    family or model at the newest version. It links there and says so; it never redirects.
    """
    pages: dict[str, str] = {}
    for c in document["cells"]:
        if newest[c["engine"]] == c["engine_version"]:
            on = f"on {ENGINE_TITLES.get(c['engine'], c['engine'])} {c['engine_version']}"
            pages[c["page"]] = f"{_plain_family(common['family_names'].get(c['family'], c['family']))} {on}"
            pages.update({row["page"]: f"{model} {on}" for model, row in c.get("models", {}).items()})
    # It is served at any depth, so its links must be absolute.
    html = env.get_template("404.html").render(
        root=base_url, page_url=None, moved={"base": urlsplit(base_url).path, "pages": pages}, **common
    )
    (out_dir / "404.html").write_text(html, encoding="utf-8")


def _shown_status(status: Status, disputed: bool) -> str:
    """A fixture's status as its page shows it."""
    return f"{STATUS_LABELS[status.value]} (disputed)" if disputed else STATUS_LABELS[status.value]


def _fixture_scope(model: str, reference: str) -> str:
    """Evidence basis of one fixture for ``model``, as the model page shows it."""
    return "fixture, direct" if model == reference else f"fixture, shared format (reference {reference})"


def _site_base_url(site_url: str | None) -> str | None:
    """``site_url`` with a trailing slash; rejects anything but an absolute http(s) URL."""
    if site_url is None:
        return None
    parts = urlsplit(site_url)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment:
        raise ValueError(f"--site-url must be an absolute http(s) URL without query or fragment: {site_url!r}")
    return site_url if site_url.endswith("/") else site_url + "/"


def _sitemap(urls: Sequence[str], latest: str | None) -> str:
    """A sitemaps.org urlset; ``lastmod`` is the newest run's date when known."""
    from xml.sax.saxutils import escape

    when = _parse_time(latest) if latest else None
    lastmod = f"<lastmod>{when.date().isoformat()}</lastmod>" if when and when.year > 1 else ""
    rows = "".join(f"  <url><loc>{escape(u)}</loc>{lastmod}</url>\n" for u in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{rows}</urlset>\n"
    )
