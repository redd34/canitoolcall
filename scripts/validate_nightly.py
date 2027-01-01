"""Check a nightly artifact directory against this checkout before building the site.

    uv run python scripts/validate_nightly.py --results results
    uv run python scripts/validate_nightly.py --results results --skip mlx_lm
    uv run python scripts/validate_nightly.py --results results --previous published-results
    uv run python scripts/validate_nightly.py --results results --attempt-out attempt.json

--previous names the results files the live site was built from (fetch them with
scripts/carry_forward.py). Reports are compared with them by fixture ID, on the
status the matrix publishes. At an unchanged engine pin (name, version and commit)
every status change is a problem unless scripts/acknowledged_changes.jsonl explains
it, even if the fixture corpus changed. At a changed pin the changes are only listed,
except that a passing fixture that became unsupported needs an entry too: that is the
usual sign of an adapter that no longer fits the engine.
A report in which no fixture passes is refused at any pin, with or without --previous.
See "Unexplained status changes" in docs/PUBLISHING.md.

--attempt-out records this night's attempt for `canitoolcall matrix --attempts`, even
when validation fails: each engine is published, withheld (its report validated but
the night is incomplete), failed or unavailable (an explicit platform skip).

Use --skip mlx_lm only when its setup explicitly reported an unavailable
platform (exit 3). Never infer a skip from a missing artifact. Point --results
at a fresh directory containing one night's reports. Only --attempt-out writes a file.

--predates is for a committed snapshot that is older than an engine (the release
rehearsal checks one). A nightly must never use it, so it excludes --attempt-out.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

from canitoolcall.adapters import ENGINES
from canitoolcall.fixtures import fixtures_digest, load_fixtures, spec_dir
from canitoolcall.matrix import case_status, load_results, read_results_text, results_files
from canitoolcall.results import RunResults, Status

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
ACKNOWLEDGED = Path(__file__).resolve().with_name("acknowledged_changes.jsonl")
OPTIONAL = {"mlx_lm"}
MAX_IDS = 20
"""Fixture IDs listed per group of changes. Entries to paste are never cut."""

PASSING = {Status.PASS.value, Status.SOFT_PASS.value}
_PUBLISHABLE = [s.value for s in Status if s is not Status.ERROR]
_ACK_PROPERTIES: dict[str, Any] = {
    "engine": {"enum": sorted(ENGINES)},
    "version": {"type": "string", "minLength": 1},
    "commit": {"type": ["string", "null"], "minLength": 1},
    "from": {"enum": _PUBLISHABLE},
    "to": {"enum": _PUBLISHABLE},
    "fixtures": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True},
    "reason": {"type": "string", "pattern": r"\S"},
    "link": {"type": "string", "pattern": r"^https?://\S+$"},
}
_ACK_SCHEMA = {
    "type": "object",
    "properties": _ACK_PROPERTIES,
    "required": list(_ACK_PROPERTIES),
    "additionalProperties": False,
}


def load_acknowledgements(path: Path, inventory: Collection[str]) -> list[tuple[int, dict[str, Any]]]:
    """``(line number, entry)`` for each line of the acknowledgement file. Raises ValueError on any invalid entry."""
    validator = jsonschema.Draft202012Validator(_ACK_SCHEMA)
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            validator.validate(entry)
            if unknown := set(entry["fixtures"]) - set(inventory):
                raise ValueError(f"unknown fixture {min(unknown)}")
            if entry["from"] == entry["to"]:
                raise ValueError("from and to are the same status")
        except jsonschema.ValidationError as exc:
            raise ValueError(f"{path.name} line {number}: {exc.json_path}: {exc.message}") from exc
        except ValueError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
        entries.append((number, entry))
    return entries


def _pin(run: RunResults) -> tuple[str, str | None]:
    return run.engine.version, run.engine.commit


def _pin_label(run: RunResults) -> str:
    version, commit = _pin(run)
    return f"{version} (commit {commit[:12]})" if commit else version


def _statuses(run: RunResults) -> dict[str, str]:
    return {c.fixture_id: case_status(c, run.run.synthetic_strategies).value for c in run.cases}


def _listed(ids: Collection[str]) -> str:
    more = f" and {len(ids) - MAX_IDS} more" if len(ids) > MAX_IDS else ""
    return f"{len(ids)}: {', '.join(sorted(ids)[:MAX_IDS])}{more}"


def compare_published(
    runs: Mapping[str, RunResults],
    published: Sequence[RunResults],
    acknowledgements: Sequence[tuple[int, Mapping[str, Any]]],
    skipped: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    """Compare tonight's valid reports with the published runs; return ``(Markdown lines, problems)``."""
    explained = {
        (a["engine"], a["version"], a["commit"], a["from"], a["to"], fid): number
        for number, a in acknowledgements
        for fid in a["fixtures"]
    }
    lines = ["Compared with the published results by fixture ID:", ""]
    problems: list[str] = []
    paste: list[str] = []
    used: set[int] = set()
    for engine in sorted(runs.keys() | {r.engine.name for r in published}):
        columns = [r for r in published if r.engine.name == engine]
        run = runs.get(engine)
        if run is None:
            why = (
                "skipped tonight, so its published column goes away"
                if engine in skipped
                else "published before, but has no valid report tonight"
            )
            lines.append(f"- **{engine}**: {why}")
            continue
        if not columns:
            lines.append(f"- **{engine}** {_pin_label(run)}: no published results to compare with")
            continue
        same_pin = [r for r in columns if _pin(r) == _pin(run)]
        old = max(same_pin or columns, key=lambda r: r.run.finished_at)
        before, now = _statuses(old), _statuses(run)
        groups: dict[tuple[str, str, int | None], list[str]] = {}
        for fid in sorted(before.keys() & now.keys()):
            if before[fid] != now[fid]:
                change = (engine, *_pin(run), before[fid], now[fid], fid)
                number = explained.get(change)
                groups.setdefault((before[fid], now[fid], number), []).append(fid)
        total = sum(map(len, groups.values()))
        pin = "same pin" if same_pin else f"pin changed from {_pin_label(old)}, so only lost support blocks"
        corpus = "" if old.run.fixtures_digest == run.run.fixtures_digest else "; fixture corpus changed"
        lines.append(
            f"- **{engine}** {_pin_label(run)}, {pin}{corpus}: "
            f"{total or 'no'} status change(s) in {len(before.keys() & now.keys())} shared fixtures"
        )
        unexplained = 0
        for (was, is_now, number), ids in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1], g[0][2] or 0)):
            note = ""
            if number is not None:
                used.add(number)
                note = f" (acknowledged, line {number})"
            elif same_pin or (was in PASSING and is_now == Status.UNSUPPORTED.value):
                unexplained += len(ids)
                note = " (**not acknowledged**)"
                version, commit = _pin(run)
                entry = {"engine": engine, "version": version, "commit": commit, "from": was, "to": is_now}
                paste.append(json.dumps({**entry, "fixtures": ids, "reason": "", "link": ""}))
            lines.append(f"  - {was} -> {is_now}{note}: {_listed(ids)}")
        for label, ids_only in (("added", now.keys() - before.keys()), ("removed", before.keys() - now.keys())):
            if ids_only:
                lines.append(f"  - {label} fixtures: {_listed(ids_only)}")
        if unexplained:
            problems.append(
                f"{engine}: {unexplained} unacknowledged status change(s) at the unchanged pin {_pin_label(run)}"
                if same_pin
                else f"{engine}: {unexplained} passing fixture(s) became unsupported at the new pin {_pin_label(run)}"
            )
    lines += [
        f"- Note: {ACKNOWLEDGED.name} line {number} ({a['engine']} {a['version']}, {a['from']} -> {a['to']}) "
        "matched nothing tonight. Remove it once its change is published."
        for number, a in acknowledgements
        if number not in used
    ]
    if paste:
        lines += [
            "",
            f"If these changes are right, add these lines to `scripts/{ACKNOWLEDGED.name}` with a reason and a link:",
            "",
            "```json",
            *paste,
            "```",
        ]
    return lines, problems


def check_nightly(
    results: Path, skipped: list[str], previous: Path | None = None, predates: Collection[str] = ()
) -> tuple[dict[str, str], list[str], str, list[str]]:
    """Check every report, and its status changes since the published results in ``previous``.

    Returns ``(engine -> ok/failed/unavailable, problems in order, summary, status change lines)``.
    Problems with the reports come before unexplained status changes.

    Raises ValueError only when the skips or the checkout itself are unusable.
    """
    if len(set(skipped)) != len(skipped):
        raise ValueError("duplicate engine skip")
    if invalid := set(skipped) - OPTIONAL:
        raise ValueError(f"cannot skip: {', '.join(sorted(invalid))}")
    if unknown := set(predates) - ENGINES.keys():
        raise ValueError(f"unknown engine: {', '.join(sorted(unknown))}")
    expected = ENGINES.keys() - set(skipped) - set(predates)
    fixtures = load_fixtures([FIXTURES])
    inventory = {fx.id: fx.family for fx in fixtures}
    if not inventory or len(inventory) != len(fixtures):
        raise ValueError("checkout fixture inventory is empty or has duplicate IDs")
    digest = fixtures_digest(fixtures)
    schema = json.loads((spec_dir() / "results.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    seen: set[str] = set()
    ok: dict[str, RunResults] = {}
    problems: list[str] = []
    failures = 0
    for path in results_files(results):
        # Blame an unreadable report on the engine its file is named after.
        engine = (m := re.match(r"[a-z0-9_]+", path.name)) and m.group()
        try:
            try:
                data = json.loads(read_results_text(path))
                validator.validate(data)
                run = RunResults.from_dict(data)
            except jsonschema.ValidationError as exc:
                raise ValueError(f"{path.name}: invalid results at {exc.json_path}: {exc.message}") from exc
            except (KeyError, TypeError, ValueError, EOFError) as exc:
                raise ValueError(f"{path.name}: cannot load report: {exc}") from exc
            engine = run.engine.name
            if engine in skipped:
                raise ValueError(f"{path.name}: report for skipped engine {engine}")
            if engine not in expected:
                raise ValueError(f"{path.name}: unexpected engine {engine}")
            if engine in seen:
                raise ValueError(f"{path.name}: duplicate report for {engine}")
            seen.add(engine)
            _check_report(engine, run, data, inventory, digest, snapshot=bool(predates))
            ok[engine] = run
            failures += data["summary"]["totals"]["fail"]
        except ValueError as exc:
            problems.append(str(exc))
            seen.add(engine or "")
            ok.pop(engine or "", None)

    if missing_engines := expected - seen:
        problems.append(f"missing report(s): {', '.join(sorted(missing_engines))}")
    outcomes = {e: "unavailable" if e in skipped else "ok" if e in ok else "failed" for e in sorted(ENGINES)}
    summary = (
        f"Validated {len(seen)} engine reports, {len(inventory)} fixtures each, digest {digest}, "
        f"{failures} parser failures, 0 harness errors, skipped: {', '.join(skipped) or 'none'}"
    )
    if previous is None:
        return outcomes, problems, summary, ["Status changes were not checked: no --previous results given."]
    changes: list[str] = []
    try:
        published = load_results(previous)
        if not published:
            raise ValueError(f"no published results in {previous}")
        acknowledgements = load_acknowledgements(ACKNOWLEDGED, inventory)
        changes, unexplained = compare_published(ok, published, acknowledgements, skipped)
        problems += unexplained
    except (OSError, ValueError) as exc:
        problems.append(f"cannot check status changes: {exc}")
    return outcomes, problems, summary, changes


def _check_report(
    engine: str, run: RunResults, data: dict[str, Any], inventory: dict[str, str], digest: str, snapshot: bool = False
) -> None:
    # Otherwise an engine that drifted from its pin looks like a deliberate pin change, which blocks nothing.
    pin = run.engine.details.get("pinned_version")
    # A committed snapshot can be older than the track field. Its engine must match the pin it recorded.
    at_old_pin = snapshot and run.run.track is None and str(pin).startswith(run.engine.version)
    if run.run.track != "release" and not at_old_pin:
        raise ValueError(f"{engine}: ran version {run.engine.version}, which is not the pinned release ({pin})")
    ids = Counter(case.fixture_id for case in run.cases)
    for fid, count in ids.items():
        if count != 1:
            raise ValueError(f"{engine}: duplicate fixture {fid}")
    if unexpected := ids.keys() - inventory.keys():
        raise ValueError(f"{engine}: unexpected fixture {min(unexpected)}")
    if missing := inventory.keys() - ids.keys():
        raise ValueError(f"{engine}: missing {len(missing)} fixture(s), including {min(missing)}")
    if run.run.fixtures_digest != digest:
        raise ValueError(f"{engine}: fixture digest differs from checkout ({digest})")
    for case in run.cases:
        if case.family != inventory[case.fixture_id]:
            raise ValueError(f"{engine}: wrong family for {case.fixture_id}")
        # A failing check can outrank an error in the case status.
        if (
            case.harness_error is not None
            or case.status is Status.ERROR
            or any(check.status is Status.ERROR for check in case.checks)
        ):
            raise ValueError(f"{engine}: harness error on {case.fixture_id}")
    if run.summary() != data["summary"]:
        raise ValueError(f"{engine}: summary differs from cases")
    # Checked at any pin: a new pin or a new engine has no comparison to catch a report where nothing works.
    if not PASSING & set(_statuses(run).values()):
        raise ValueError(f"{engine}: no fixture passes, so the adapter or its environment is probably broken")


def validate_nightly(results: Path, skipped: list[str]) -> str:
    """Return a summary or raise ValueError when the reports cannot be promoted."""
    _, problems, summary, _ = check_nightly(results, skipped)
    if problems:
        raise ValueError(problems[0])
    return summary


def attempt_record(
    outcomes: dict[str, str], publish: bool, url: str | None, at: datetime | None = None
) -> dict[str, Any]:
    """The record ``canitoolcall matrix --attempts`` reads. A report that validated is published only
    when the whole night is; otherwise it is withheld and the previous evidence stays."""
    when = (at or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    ok = "published" if publish else "withheld"
    return {
        "attempted_at": when.isoformat().replace("+00:00", "Z"),
        **({"url": url} if url else {}),
        "engines": {e: ok if o == "ok" else o for e, o in outcomes.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="directory containing the nightly reports")
    parser.add_argument("--skip", action="append", default=[], metavar="ENGINE", help="explicit platform skip (mlx_lm)")
    parser.add_argument(
        "--predates", action="append", default=[], metavar="ENGINE", help="engine added after this committed snapshot"
    )
    parser.add_argument(
        "--previous",
        type=Path,
        metavar="DIR",
        help="published results files (from scripts/carry_forward.py) to compare each fixture's status with",
    )
    parser.add_argument(
        "--attempt-out",
        type=Path,
        help="also write this night's attempt record for `canitoolcall matrix --attempts`, even when validation fails",
    )
    parser.add_argument("--attempt-url", help="link to this attempt's workflow run, recorded with the attempt")
    parser.add_argument(
        "--engine-jobs",
        default="success",
        help="the engine jobs' overall result; anything but success withholds every report in the attempt record",
    )
    args = parser.parse_args(argv)
    if args.predates and args.attempt_out is not None:
        parser.error("--predates is for committed snapshots, not for a nightly attempt")
    try:
        outcomes, problems, summary, changes = check_nightly(args.results, args.skip, args.previous, args.predates)
    except (OSError, ValueError) as exc:
        print(f"Nightly validation failed: {exc}", file=sys.stderr)
        return 1
    if args.attempt_out is not None:
        record = attempt_record(outcomes, not problems and args.engine_jobs == "success", args.attempt_url)
        args.attempt_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if problems:
        print(f"Nightly validation failed: {problems[0]}", file=sys.stderr)
        for more in problems[1:]:
            print(f"Also: {more}", file=sys.stderr)
    else:
        print(summary)
    print("", *changes, sep="\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
