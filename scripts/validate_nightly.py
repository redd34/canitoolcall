"""Check a nightly artifact directory against this checkout before building the site.

    uv run python scripts/validate_nightly.py --results results
    uv run python scripts/validate_nightly.py --results results --skip mlx_lm
    uv run python scripts/validate_nightly.py --results results --attempt-out attempt.json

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
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

from canitoolcall.adapters import ENGINES
from canitoolcall.fixtures import fixtures_digest, load_fixtures, spec_dir
from canitoolcall.matrix import read_results_text, results_files
from canitoolcall.results import RunResults, Status

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
OPTIONAL = {"mlx_lm"}


def check_nightly(
    results: Path, skipped: list[str], predates: Collection[str] = ()
) -> tuple[dict[str, str], list[str], str]:
    """Check every report; return ``(engine -> ok/failed/unavailable, problems in order, summary)``.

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
    ok: set[str] = set()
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
            _check_report(engine, run, data, inventory, digest)
            ok.add(engine)
            failures += data["summary"]["totals"]["fail"]
        except ValueError as exc:
            problems.append(str(exc))
            seen.add(engine or "")
            ok.discard(engine or "")

    if missing_engines := expected - seen:
        problems.append(f"missing report(s): {', '.join(sorted(missing_engines))}")
    outcomes = {e: "unavailable" if e in skipped else "ok" if e in ok else "failed" for e in sorted(ENGINES)}
    summary = (
        f"Validated {len(seen)} engine reports, {len(inventory)} fixtures each, digest {digest}, "
        f"{failures} parser failures, 0 harness errors, skipped: {', '.join(skipped) or 'none'}"
    )
    return outcomes, problems, summary


def _check_report(engine: str, run: RunResults, data: dict[str, Any], inventory: dict[str, str], digest: str) -> None:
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


def validate_nightly(results: Path, skipped: list[str]) -> str:
    """Return a summary or raise ValueError when the reports cannot be promoted."""
    _, problems, summary = check_nightly(results, skipped)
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
        outcomes, problems, summary = check_nightly(args.results, args.skip, args.predates)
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
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
