"""Diagnostic slices of a model's verified fixtures. Never used to compute its verdict."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from canitoolcall.checks import CROSS_MODE_CHECKS
from canitoolcall.fixtures import Fixture
from canitoolcall.matrix import case_status, is_realistic, skipped_summary
from canitoolcall.results import CaseResult, CheckResult, Status, worst_status

_MODES: tuple[str, ...] = ("Non-streaming", "Realistic streaming", "Cross-mode")
_STRESS = "Synthetic stress"


def scenario_label(fixture: Fixture) -> str:
    # Some broken outputs have a required parse, e.g. a complete call before
    # a second, truncated one. Don't lump those in with ordinary single calls.
    if fixture.truncated:
        return "Recovery · truncated"
    if "malformed" in fixture.tags:
        return "Recovery · malformed"
    if fixture.expected is None:
        return "Recovery · expected error"
    calls = len(fixture.expected.tool_calls)
    label = ("No call", "Single call", "Parallel calls")[min(calls, 2)]
    return f"{label} with reasoning" if fixture.expected.reasoning_content else label


def split_counts(
    cases: Iterable[CaseResult], fixtures: Mapping[str, Fixture], synthetic: Collection[str]
) -> dict[str, dict[str, int]]:
    """Cases per status, apart for ordinary and recovery fixtures (cut-off or malformed output)."""
    counts = {kind: {s.value: 0 for s in Status} for kind in ("ordinary", "recovery")}
    for case in cases:
        kind = "recovery" if scenario_label(fixtures[case.fixture_id]).startswith("Recovery") else "ordinary"
        counts[kind][case_status(case, synthetic).value] += 1
    return counts


def _mode(check: CheckResult, synthetic: Collection[str]) -> str:
    # Even a comparison against non-streaming can use a synthetic stream.
    if not is_realistic(check.strategy, synthetic):
        return _STRESS
    if check.check in CROSS_MODE_CHECKS:
        return "Cross-mode"
    return "Non-streaming" if check.strategy == "nonstream" else "Realistic streaming"


@dataclass
class Scenario:
    fixtures: int = 0
    modes: dict[str, Counter[str]] = field(default_factory=dict)


@dataclass
class Breakdown:
    scenarios: dict[str, Scenario]
    columns: tuple[str, ...]
    skipped: dict[str, tuple[int, str]]


def model_breakdown(
    cases: Sequence[CaseResult], fixtures: Mapping[str, Fixture], synthetic: Collection[str]
) -> Breakdown:
    """Count each matching fixture once per mode where at least one check applied."""
    scenarios: dict[str, Scenario] = defaultdict(Scenario)
    for case in cases:
        row = scenarios[scenario_label(fixtures[case.fixture_id])]
        row.fixtures += 1
        if case.status is Status.UNSUPPORTED:
            continue
        by_mode: dict[str, list[Status]] = defaultdict(list)
        for check in case.checks:
            if check.status is not Status.UNSUPPORTED:
                by_mode[_mode(check, synthetic)].append(check.status)
        for mode, statuses in by_mode.items():
            row.modes.setdefault(mode, Counter())[worst_status(statuses).value] += 1

    columns = _MODES
    if any(_STRESS in row.modes for row in scenarios.values()):
        columns += (_STRESS,)
    return Breakdown(dict(sorted(scenarios.items())), columns, skipped_summary(cases))
