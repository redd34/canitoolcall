"""Replay report checks shared by both upstream-PR verifiers.

`verify_upstream_pr.py` (Python overlays) and `verify_compiled_pr.py` (full
compiled builds) both replay fixtures at a PR's base and head with
`canitoolcall run`. Neither may report a comparison unless each side wrote one
complete results file and both sides cover the requested fixtures. A ReportError
is a RuntimeError, which both verifiers turn into exit code 3. Stdlib only:
the Python verifier imports this before any engine environment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from canitoolcall.fixtures import default_fixtures_dir, load_fixtures

STATUSES = frozenset({"pass", "soft_pass", "fail", "error", "unsupported"})


class ReportError(RuntimeError):
    """A replay produced no complete, valid results report."""


def expected_ids(root: Path, families: list[str]) -> set[str]:
    """Snapshot the requested inventory before either build or overlay runs."""
    # Both subprocesses run from root, even for a relative CANITOOLCALL_FIXTURES.
    fixtures = load_fixtures([root / default_fixtures_dir()], families=families)
    if missing := sorted(set(families) - {fx.family for fx in fixtures}):
        raise ReportError(f"no fixtures for requested families: {', '.join(missing)}")
    ids = {fx.id for fx in fixtures}
    if not ids or len(ids) != len(fixtures):
        raise ReportError("fixture selection is empty or contains duplicate IDs")
    return ids


def read_cases(out: Path, exit_code: int) -> dict[str, str]:
    """Return fixture_id -> status from the one results file `canitoolcall run` wrote to `out`."""
    # `canitoolcall run` exits 1 when any fixture fails, which is expected here.
    # Other exits cannot establish a usable replay, even if a report was written.
    if exit_code not in (0, 1):
        raise ReportError(f"replay exited {exit_code}")
    found = sorted(out.glob("*.json"))
    if len(found) != 1:
        raise ReportError(f"expected exactly one results JSON file, found {len(found)}")
    try:
        result = json.loads(found[0].read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ReportError(f"cannot read results JSON {found[0].name}: {e}") from e
    if not isinstance(result, dict) or not isinstance(result.get("cases"), list) or not result["cases"]:
        raise ReportError("results must contain a nonempty cases list")
    cases: dict[str, str] = {}
    for i, case in enumerate(result["cases"]):
        if not isinstance(case, dict):
            raise ReportError(f"case {i} must be an object")
        fixture_id, status = case.get("fixture_id"), case.get("status")
        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise ReportError(f"case {i} must have a nonempty string fixture_id")
        if fixture_id in cases:
            raise ReportError(f"duplicate fixture_id: {fixture_id!r}")
        if not isinstance(status, str) or status not in STATUSES:
            raise ReportError(f"invalid status for {fixture_id!r}: {status!r}")
        # A failing parser check can outrank a harness error in the case status.
        checks = case.get("checks", [])
        if not isinstance(checks, list) or not all(
            isinstance(c, dict) and isinstance(c.get("status"), str) and c["status"] in STATUSES for c in checks
        ):
            raise ReportError(f"invalid checks for {fixture_id!r}")
        if case.get("harness_error") is not None or any(c["status"] == "error" for c in checks):
            status = "error"
        cases[fixture_id] = status
    return cases


def check_inventories(base: dict[str, str], head: dict[str, str]) -> None:
    """Refuse to compare base and head unless they replayed the same fixture IDs."""
    if base.keys() == head.keys():
        return
    lines = ["base and head fixture inventories differ; comparison is incomplete"]
    if missing := sorted(base.keys() - head.keys()):
        lines.append(f"missing at head: {', '.join(missing)}")
    if added := sorted(head.keys() - base.keys()):
        lines.append(f"added at head: {', '.join(added)}")
    raise ReportError("\n".join(lines))


class Comparison(TypedDict):
    fixtures: int
    unsupported: int
    changed: list[tuple[str, str, str]]
    fixed: int
    regressed: int


def compare(base: dict[str, str], head: dict[str, str], expected: set[str]) -> Comparison:
    """Compare only complete, error-free replays with stable parser coverage."""
    check_inventories(base, head)
    if missing := sorted(expected - base.keys()):
        raise ReportError(f"missing at both revisions: {', '.join(missing)}")
    if extra := sorted(base.keys() - expected):
        raise ReportError(f"unexpected at both revisions: {', '.join(extra)}")
    for side, cases in (("base", base), ("head", head)):
        if errors := sorted(key for key, status in cases.items() if status == "error"):
            raise ReportError(f"harness error at {side}: {', '.join(errors)}")

    changed = sorted((key, base[key], head[key]) for key in base if base[key] != head[key])
    coverage = [f"{key}: {old} -> {new}" for key, old, new in changed if "unsupported" in (old, new)]
    if coverage:
        raise ReportError("support coverage changed; comparison is incomplete\n" + "\n".join(coverage))
    unsupported = sum(status == "unsupported" for status in head.values())
    if unsupported == len(head):
        raise ReportError("no supported fixtures were replayed")
    good = {"pass", "soft_pass"}
    return {
        "fixtures": len(base),
        "unsupported": unsupported,
        "changed": changed,
        "fixed": sum(old == "fail" and new in good for _, old, new in changed),
        "regressed": sum(old in good and new == "fail" for _, old, new in changed),
    }


def print_comparison(result: Comparison) -> None:
    other = len(result["changed"]) - result["fixed"] - result["regressed"]
    print(
        f"fixtures replayed: {result['fixtures']} ({result['unsupported']} unsupported)   "
        f"fixed: {result['fixed']}   regressed: {result['regressed']}   other changes: {other}"
    )
    for key, old, new in result["changed"]:
        print(f"  {key}: {old} -> {new}")
