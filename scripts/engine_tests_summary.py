"""Count one engine's warm pytest run for the nightly job, and catch an unexpected zero.

    uv run pytest -q --engine vllm --junitxml=engine-tests.xml; code=$?
    uv run python scripts/engine_tests_summary.py --engine vllm --junit engine-tests.xml \\
        --pytest-exit "$code" --json nightly-results/engine-tests/vllm.json --summary "$GITHUB_STEP_SUMMARY"

Prints a Markdown line (appended to --summary too) and writes executed, passed,
failed and skipped counts to --json. Exits 1 when a test failed or was skipped,
pytest itself failed, or no test executed: an engine that set up successfully must
run all its marked tests, so a skip means a file is missing, and zero means the
selection or the skip logic is broken. Keep the JSON out of the results directory's
top level, which holds only results files.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

SHOWN = 10


def summarize(engine: str, junit: Path, pytest_exit: int) -> dict[str, Any]:
    """Counts from a pytest JUnit XML report; a missing or unreadable report counts as zero."""
    passed: list[str] = []
    failed: list[str] = []
    skips: Counter[str] = Counter()
    cases: list[ET.Element] = []
    error = None
    try:
        cases = list(ET.parse(junit).getroot().iter("testcase"))
    except (OSError, ET.ParseError) as exc:
        error = f"no readable JUnit report: {exc}"
    for case in cases:
        test_id = f"{case.get('classname')}::{case.get('name')}"
        tags = {child.tag: child for child in case}
        if "failure" in tags or "error" in tags:
            failed.append(test_id)
        elif "skipped" in tags:
            skips[tags["skipped"].get("message") or "no reason given"] += 1
        else:
            passed.append(test_id)
    executed = len(passed) + len(failed)
    problems = []
    if error:
        problems.append(error)
    if executed == 0:
        problems.append("unexpected zero: no engine test executed although the engine set up")
    if failed:
        problems.append(f"{len(failed)} engine test(s) failed")
    if skips and executed:
        problems.append(f"{sum(skips.values())} engine test(s) skipped although the engine set up")
    if pytest_exit != 0 and executed and not failed:
        problems.append(f"pytest exited {pytest_exit}")
    return {
        "engine": engine,
        "pytest_exit": pytest_exit,
        "executed": executed,
        "passed": len(passed),
        "failed": len(failed),
        "skipped": sum(skips.values()),
        "ok": not problems,
        "problems": problems,
        "failures": failed,
        "skip_reasons": dict(skips.most_common()),
    }


def markdown(report: dict[str, Any]) -> str:
    r = report
    lines = [
        f"**{r['engine']} engine tests: {'ok' if r['ok'] else 'FAILED'}.** {r['executed']} executed "
        f"({r['passed']} passed, {r['failed']} failed), {r['skipped']} skipped, pytest exit {r['pytest_exit']}."
    ]
    lines += [f"- {p}" for p in r["problems"]]
    lines += [f"- failed: `{t}`" for t in r["failures"][:SHOWN]]
    lines += [f"- skipped {n}: {why}" for why, n in list(r["skip_reasons"].items())[:SHOWN]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--junit", type=Path, required=True, help="pytest --junitxml report")
    parser.add_argument("--pytest-exit", type=int, required=True, help="pytest's exit code")
    parser.add_argument("--json", type=Path, required=True, help="where to write the counts")
    parser.add_argument("--summary", type=Path, help="Markdown file to append to (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    report = summarize(args.engine, args.junit, args.pytest_exit)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = markdown(report)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write(text)
    print(text, end="")
    for problem in report["problems"]:
        print(f"::error title={args.engine} engine tests::{problem}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
