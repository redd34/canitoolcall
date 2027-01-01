"""Render validated probe counts and scenarios as Markdown for GITHUB_STEP_SUMMARY.

Run with Python >= 3.10 and the standard library, independently of the installed CLI.
The Action passes through the exit code separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Always load the validator from this Action checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canitoolcall.probe_summary import summary_report

COLUMNS = ("nonstream", "stream", "equiv")


def _column(o: dict[str, Any]) -> str:
    if o["check"] == "stream_equals_nonstream":
        return "equiv"
    return "stream" if o["stream"] else "nonstream"


def render(report: dict[str, Any], exit_code: str | None = None) -> str:
    # Only fixed identifiers and counts can reach Markdown, even for a local detailed report.
    validated = summary_report(report)
    head = ", ".join(f"{count} {status}" for status, count in validated["summary"].items())
    if exit_code is not None:
        if exit_code not in ("0", "1", "2"):
            raise ValueError("Invalid exit code")
        head += f" (exit code {exit_code})"
    outcomes = validated["outcomes"]
    api_column = any(o["api"] != "chat" for o in outcomes)
    headers = ["scenario", "non-stream", "stream", "structural match"]
    if api_column:
        headers.insert(0, "api")
    out = [
        f"### CanIToolCall probe: {head}",
        "",
        "| " + " | ".join(headers) + " |",
        "|---" * len(headers) + "|",
    ]
    cells: dict[tuple[str, str], dict[str, str]] = {}
    for o in outcomes:
        key = (o["api"], o["scenario_id"])
        status = o["status"]
        cells.setdefault(key, {})[_column(o)] = f"**{status}**" if status in ("fail", "error") else status
    for (api, sid), row in cells.items():
        fields = [api, sid] if api_column else [sid]
        fields.extend(row.get(c, "-") for c in COLUMNS)
        out.append("| " + " | ".join(fields) + " |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("report", type=Path, help="Probe summary or detailed JSON file")
    p.add_argument("--exit-code", choices=("0", "1", "2"), help="the probe's exit code, shown in the header")
    args = p.parse_args(argv)
    try:
        markdown = render(json.loads(args.report.read_text(encoding="utf-8")), args.exit_code)
    except (OSError, ValueError, RecursionError):
        markdown = (
            "### CanIToolCall probe: no report\n\n"
            f"`canitoolcall probe` exited with code {args.exit_code or '?'} and wrote no readable report "
            "(setup, usage or connectivity failure). See the step log.\n"
        )
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
