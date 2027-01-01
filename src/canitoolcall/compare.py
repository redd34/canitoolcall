"""What changed between two runs: the upgrade check behind ``canitoolcall compare``.

Verdicts are compared fixture by fixture, over realistic strategies only, and
separately for non-streaming and streaming replays. Checks that compare parses
with each other blame neither mode; they count through the overall status only.
A comparison is refused (:class:`CompareError`) when a difference could come
from different fixtures, strategies or check policy, or when a harness error
leaves a verdict unknown.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from canitoolcall.breakdowns import scenario_label
from canitoolcall.checks import CROSS_MODE_CHECKS, NONSTREAM
from canitoolcall.fixtures import Fixture
from canitoolcall.matrix import (
    _digest_matches,
    _load_corpus,
    case_status,
    is_realistic,
    load_results,
    load_results_file,
    no_results_hint,
)
from canitoolcall.results import CaseResult, CheckResult, RunResults, Status, worst_status

COMPARE_SCHEMA_VERSION = "1.0"

KINDS: dict[str, str] = {
    "regressed": "passed before and fails now, in at least one mode",
    "lost": "had a verdict before and is unsupported now",
    "weaker": "still passes or still fails, with a worse result in some mode",
    "fixed": "failed before and passes now",
    "improved": "still passes or still fails, with a better result in some mode",
    "gained": "was unsupported before and has a verdict now",
}
"""Kinds of change, in report order."""

BREAKING = ("regressed", "lost")
"""Kinds that fail the default gate."""

NON_STREAMING, STREAMING, CROSS_MODE = "non-streaming", "streaming", "cross-mode"
_GOOD = (Status.PASS, Status.SOFT_PASS)
_RANK = {Status.PASS: 0, Status.SOFT_PASS: 1, Status.FAIL: 2}


class CompareError(ValueError):
    """The two runs cannot support a reliable comparison."""


@dataclass(frozen=True)
class Change:
    fixture_id: str
    family: str
    kind: str
    base: str
    head: str
    modes: Mapping[str, tuple[str, str]]
    """Mode -> (base, head) status, for modes both runs have a verdict for. ``cross-mode`` holds the checks
    that compare parses with each other."""
    detail: str | None
    """The first check behind the new verdict, or why the case is unsupported."""
    scenario: str | None
    models: tuple[str, ...]
    """Models listing this fixture; the first is the one that was replayed."""


@dataclass(frozen=True)
class ModelImpact:
    model: str
    fixtures: int
    basis: str
    """``direct`` (replayed as this model), ``shared`` (another model with the same format) or ``mixed``."""
    counts: Mapping[str, int]

    @property
    def breaking(self) -> int:
        return sum(self.counts.get(k, 0) for k in BREAKING)


@dataclass(frozen=True)
class RunComparison:
    base: RunResults
    head: RunResults
    compared: int
    scored: int
    """Compared fixtures with a parser verdict in both runs."""
    changes: tuple[Change, ...]
    models: tuple[ModelImpact, ...]
    """The requested models, or every model with a change."""
    only_base: tuple[str, ...]
    only_head: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def counts(self) -> dict[str, int]:
        found = Counter(c.kind for c in self.changes)
        return {k: found[k] for k in KINDS}

    @property
    def breaking(self) -> bool:
        return any(c.kind in BREAKING for c in self.changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": _identity(self.base),
            "head": _identity(self.head),
            "compared": self.compared,
            "scored": self.scored,
            "breaking": self.breaking,
            "counts": self.counts,
            "changes": [
                {
                    "fixture_id": c.fixture_id,
                    "family": c.family,
                    "kind": c.kind,
                    "base": c.base,
                    "head": c.head,
                    "modes": {m: {"base": b, "head": h} for m, (b, h) in c.modes.items()},
                    "detail": c.detail,
                    "scenario": c.scenario,
                    "models": list(c.models),
                }
                for c in self.changes
            ],
            "models": [
                {"model": m.model, "fixtures": m.fixtures, "basis": m.basis, "counts": dict(m.counts)}
                for m in self.models
            ],
            "only_base": list(self.only_base),
            "only_head": list(self.only_head),
            "notes": list(self.notes),
        }


def _identity(run: RunResults) -> dict[str, Any]:
    return {
        "engine": run.engine.name,
        "version": run.engine.version,
        "commit": run.engine.commit,
        "finished_at": run.run.finished_at,
        "run_id": run.run.run_id,
        "canitoolcall_version": run.canitoolcall_version,
        "suite_commit": run.run.suite_commit,
        "fixtures_digest": run.run.fixtures_digest,
    }


# --------------------------------------------------------------------------- one pair of runs


def compare_runs(
    base: RunResults,
    head: RunResults,
    *,
    families: Collection[str] = (),
    models: Sequence[str] = (),
) -> RunComparison:
    """Compare the fixtures both runs replayed, optionally only some families or models."""
    _check_policy(base, head)
    corpus = _load_corpus(None)
    # Fixture metadata may only be used for a run whose digest proves it replayed these exact records.
    base_known, head_known = _digest_matches(base, corpus), _digest_matches(head, corpus)
    if base.run.fixtures_digest != head.run.fixtures_digest and not (base_known and head_known):
        raise CompareError(
            "the fixtures may differ: the runs have different fixture digests and at least one does not match "
            "this version's corpus. Compare runs of the same fixtures"
        )
    known: Mapping[str, Fixture] = corpus.fixtures if base_known or head_known else {}
    if models and not known:
        raise CompareError("cannot select models: these runs do not match this version's fixture corpus")

    old, new = _by_id(base, "base"), _by_id(head, "head")
    if families:
        if unknown := sorted(set(families) - {c.family for c in (*old.values(), *new.values())}):
            raise CompareError(f"neither run has family {', '.join(unknown)}")
        old = {i: c for i, c in old.items() if c.family in families}
        new = {i: c for i, c in new.items() if c.family in families}
    wanted = _resolve_models(models, [known[i] for i in old.keys() & new.keys()]) if models else ()
    if wanted:
        old = {i: c for i, c in old.items() if set(wanted) & set(known[i].models)}
        new = {i: c for i, c in new.items() if set(wanted) & set(known[i].models)}

    ids = sorted(old.keys() & new.keys())
    if not ids:
        raise CompareError("the runs have no fixture in common for this selection")
    for side, run, cases in (("base", base, old), ("head", head, new)):
        if broken := [i for i in ids if _harness_error(cases[i], run.run.synthetic_strategies)]:
            more = f" and {len(broken) - 5} more" if len(broken) > 5 else ""
            raise CompareError(
                f"harness error in the {side} run ({run.engine.name} {run.engine.version}), so these verdicts are "
                f"unknown: {', '.join(broken[:5])}{more}"
            )
    if uneven := [i for i in ids if _ran_differently(old[i], new[i], base, head)]:
        more = f" and {len(uneven) - 5} more" if len(uneven) > 5 else ""
        raise CompareError(
            f"a strategy was skipped in one run only, so these verdicts do not cover the same streams: "
            f"{', '.join(uneven[:5])}{more}"
        )
    if all(old[i].status is Status.UNSUPPORTED and new[i].status is Status.UNSUPPORTED for i in ids):
        raise CompareError("no parser verdict in either run for this selection (every case is unsupported)")

    found = [_change(old[i], new[i], base, head, known.get(i)) for i in ids]
    changes = sorted((c for c in found if c), key=lambda c: (list(KINDS).index(c.kind), c.fixture_id))
    return RunComparison(
        base=base,
        head=head,
        compared=len(ids),
        scored=sum(Status.UNSUPPORTED not in (old[i].status, new[i].status) for i in ids),
        changes=tuple(changes),
        models=_impacts(changes, [known[i] for i in ids if i in known], wanted),
        only_base=tuple(sorted(old.keys() - new.keys())),
        only_head=tuple(sorted(new.keys() - old.keys())),
        notes=_notes(base, head),
    )


def _check_policy(base: RunResults, head: RunResults) -> None:
    b, h = base.run, head.run
    if b.normalization != h.normalization:
        raise CompareError(f"the runs use different normalization ({b.normalization} and {h.normalization})")
    if set(b.strategies) != set(h.strategies):
        raise CompareError(
            f"the runs use different strategies ({', '.join(b.strategies)} and {', '.join(h.strategies)})"
        )
    if b.checks is not None and h.checks is not None and set(b.checks) != set(h.checks):
        raise CompareError(f"the runs use different checks ({', '.join(b.checks)} and {', '.join(h.checks)})")


def _by_id(run: RunResults, side: str) -> dict[str, CaseResult]:
    cases = {c.fixture_id: c for c in run.cases}
    if len(cases) != len(run.cases):
        raise CompareError(f"the {side} run lists a fixture more than once")
    return cases


def _resolve_models(names: Sequence[str], fixtures: Sequence[Fixture]) -> tuple[str, ...]:
    """Exact repository IDs, ignoring case. A near miss is an error, never a guess."""
    repos = {m.lower(): m for f in fixtures for m in f.models}
    out: list[str] = []
    for name in names:
        if (repo := repos.get(name.lower())) is None:
            tail = name.lower().rsplit("/", 1)[-1]
            near = sorted(m for key, m in repos.items() if tail in key)[:5]
            hint = f"; did you mean {', '.join(near)}?" if near else ""
            raise CompareError(f"no compared fixture lists model {name}{hint}")
        out.append(repo)
    return tuple(dict.fromkeys(out))


def _harness_error(case: CaseResult, synthetic: Collection[str]) -> bool:
    # A failing check outranks an error in the case status, so look at the checks too.
    if case.harness_error is not None or case_status(case, synthetic) is Status.ERROR:
        return True
    return any(c.status is Status.ERROR and is_realistic(c.strategy, synthetic) for c in case.checks)


def _ran_differently(old: CaseResult, new: CaseResult, base: RunResults, head: RunResults) -> bool:
    if Status.UNSUPPORTED in (old.status, new.status):  # lost, gained or never covered: nothing ran on one side
        return False
    before, after = (
        {s for s in case.skipped_strategies if is_realistic(s, run.run.synthetic_strategies)}
        for case, run in ((old, base), (new, head))
    )
    return before != after


def _mode_checks(case: CaseResult, synthetic: Collection[str]) -> dict[str, list[CheckResult]]:
    modes: dict[str, list[CheckResult]] = {NON_STREAMING: [], STREAMING: [], CROSS_MODE: []}
    for check in case.checks:
        if check.status is Status.UNSUPPORTED or not is_realistic(check.strategy, synthetic):
            continue
        if check.check in CROSS_MODE_CHECKS:
            modes[CROSS_MODE].append(check)
        else:
            modes[NON_STREAMING if check.strategy == NONSTREAM else STREAMING].append(check)
    return {m: checks for m, checks in modes.items() if checks}


def _classify(base: Status, head: Status, modes: Collection[tuple[Status, Status]]) -> str | None:
    if base is Status.UNSUPPORTED or head is Status.UNSUPPORTED:
        if base is head:
            return None
        return "lost" if head is Status.UNSUPPORTED else "gained"
    pairs = [(base, head), *modes]
    if any(b in _GOOD and h is Status.FAIL for b, h in pairs):
        return "regressed"
    if base is Status.FAIL and head in _GOOD:
        return "fixed"
    if any(_RANK[h] > _RANK[b] for b, h in pairs):
        return "weaker"
    return "improved" if any(_RANK[h] < _RANK[b] for b, h in pairs) else None


def _change(
    old: CaseResult, new: CaseResult, base: RunResults, head: RunResults, fixture: Fixture | None
) -> Change | None:
    before = case_status(old, base.run.synthetic_strategies)
    after = case_status(new, head.run.synthetic_strategies)
    old_modes = _mode_checks(old, base.run.synthetic_strategies)
    new_modes = _mode_checks(new, head.run.synthetic_strategies)
    modes = {
        m: (worst_status(c.status for c in old_modes[m]), worst_status(c.status for c in new_modes[m]))
        for m in old_modes
        if m in new_modes
    }
    kind = _classify(before, after, [pair for m, pair in modes.items() if m != CROSS_MODE])
    if kind is None:
        return None
    return Change(
        fixture_id=new.fixture_id,
        family=new.family,
        kind=kind,
        base=before.value,
        head=after.value,
        modes={m: (b.value, h.value) for m, (b, h) in modes.items()},
        detail=_detail(new, new_modes, modes),
        scenario=scenario_label(fixture) if fixture else None,
        models=fixture.models if fixture else (),
    )


def _detail(
    case: CaseResult, checks: Mapping[str, Sequence[CheckResult]], modes: Mapping[str, tuple[Status, Status]]
) -> str | None:
    if case.status is Status.UNSUPPORTED:
        return case.reason
    # Explain the mode that got worse before one that was already failing, and either before a cross-mode check.
    order = sorted(checks, key=lambda m: (m == CROSS_MODE, m not in modes or _RANK[modes[m][1]] <= _RANK[modes[m][0]]))
    rows = [c for m in order for c in checks[m]]
    for status in (Status.FAIL, Status.SOFT_PASS):
        if first := next((c for c in rows if c.status is status), None):
            return f"{first.check}: {first.detail}" if first.detail else first.check
    return None


def _impacts(changes: Sequence[Change], fixtures: Sequence[Fixture], wanted: Sequence[str]) -> tuple[ModelImpact, ...]:
    out: list[ModelImpact] = []
    for model in wanted or sorted({m for c in changes for m in c.models}):
        listed = [f for f in fixtures if model in f.models]
        direct = sum(f.reference_model == model for f in listed)
        basis = "direct" if direct == len(listed) else "mixed" if direct else "shared"
        found = Counter(c.kind for c in changes if model in c.models)
        out.append(ModelImpact(model, len(listed), basis, {k: found[k] for k in KINDS if found[k]}))
    return tuple(sorted(out, key=lambda m: -m.breaking))


def _notes(base: RunResults, head: RunResults) -> tuple[str, ...]:
    notes: list[str] = []
    if base.engine.name != head.engine.name:
        notes.append("Different engines: this compares two parsers, not an upgrade.")
    elif (base.engine.version, base.engine.commit) == (head.engine.version, head.engine.commit):
        notes.append(
            "Both runs have the same engine version, so any change comes from this suite, its adapter or the "
            "environment, not from an engine release."
        )
    if (
        base.canitoolcall_version != head.canitoolcall_version
        or base.run.suite_commit != head.run.suite_commit
        or base.run.suite_dirty
        or head.run.suite_dirty
    ):
        notes.append(
            f"The runs may use different canitoolcall code (versions {base.canitoolcall_version} and "
            f"{head.canitoolcall_version}), so check the adapter's history before you blame the engine for a change."
        )
    return tuple(notes)


# --------------------------------------------------------------------------- files, directories and output


def load_runs(path: Path) -> list[RunResults]:
    """The runs in a results file, or in a directory of them."""
    if not path.is_dir():
        return [load_results_file(path)]
    runs = load_results(path)
    if not runs:
        raise CompareError(no_results_hint(path))
    return runs


def pair_runs(
    base: Sequence[RunResults], head: Sequence[RunResults], engines: Collection[str] = ()
) -> list[tuple[RunResults, RunResults]]:
    """Pair runs by engine. Two single runs always form a pair, so two engines can be compared."""
    if len(base) == len(head) == 1 and not engines:
        return [(base[0], head[0])]
    sides: list[dict[str, RunResults]] = []
    for side, runs in (("base", base), ("head", head)):
        by_engine: dict[str, RunResults] = {}
        for run in runs:
            if engines and run.engine.name not in engines:
                continue
            if run.engine.name in by_engine:
                raise CompareError(f"the {side} side has several {run.engine.name} runs; pass one results file")
            by_engine[run.engine.name] = run
        sides.append(by_engine)
    old, new = sides
    if missing := sorted((set(engines) or old.keys()) - (old.keys() & new.keys())):
        raise CompareError(f"no run to compare on both sides for {', '.join(missing)}; use --engine to choose engines")
    return [(old[e], new[e]) for e in sorted(old)]


def report(comparisons: Sequence[RunComparison]) -> dict[str, Any]:
    return {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "breaking": any(c.breaking for c in comparisons),
        "comparisons": [c.to_dict() for c in comparisons],
    }


def render_text(c: RunComparison) -> str:
    base, head = c.base.engine, c.head.engine
    target = head.version if head.name == base.name else f"{head.name} {head.version}"
    counts = ", ".join(f"{n} {k}" for k, n in c.counts.items() if n) or "no changes"
    lines = [
        f"{base.name} {base.version} -> {target}: {counts}",
        f"  {c.compared} fixtures compared, {c.scored} with a parser verdict in both runs",
    ]
    for label, ids in (("base", c.only_base), ("head", c.only_head)):
        if ids:
            lines.append(f"  {len(ids)} only in the {label} run, not compared")
    for kind, meaning in KINDS.items():
        rows = [x for x in c.changes if x.kind == kind]
        if rows:
            lines += ["", f"{kind} ({len(rows)}): {meaning}"]
        for x in rows:
            scenario = f"  [{x.scenario}]" if x.scenario else ""
            # A cross-mode change only needs a mention when neither mode changed by itself.
            own = {m: pair for m, pair in x.modes.items() if m != CROSS_MODE}
            shown = own if any(b != h for b, h in own.values()) else x.modes
            modes = "; ".join(f"{m} {b} -> {h}" if b != h else f"{m} still {h}" for m, (b, h) in shown.items())
            lines.append(f"  {x.fixture_id}{scenario}")
            lines.append(f"    {modes or f'{x.base} -> {x.head}'}")
            if x.detail and kind in (*BREAKING, "weaker"):
                lines.append(f"    {x.detail}")
    if c.models:
        lines += ["", "models"]
    for m in c.models:
        what = ", ".join(f"{n} {k}" for k, n in m.counts.items()) or "no changes"
        lines.append(f"  {m.model}: {what} ({m.fixtures} fixtures, {m.basis} evidence)")
    if c.notes:
        lines += ["", *(f"note: {n}" for n in c.notes)]
    return "\n".join(lines)
