"""Read parser evidence and optionally compare a user-selected local probe summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from canitoolcall.lookup import DEFAULT_MATRIX, LookupFailure, format_table, load_matrix, lookup, page_base
from canitoolcall.probe_summary import summary_report


def probe_notes(path: Path) -> list[str]:
    """Accept only the shareable format. Never quote raw values or validation errors."""
    supplied = json.loads(path.read_bytes())
    data = summary_report(supplied)
    if data != supplied:
        raise ValueError("expected a minimal probe summary")
    counts = ", ".join(f"{n} {status}" for status, n in data["summary"].items())
    lines = [f"Local probe ({counts}). Verify the model and engine pin separately."]
    for row in data["outcomes"]:
        if row["status"] in ("fail", "error"):
            mode = "stream" if row["stream"] else "non-stream"
            if row["check"] == "stream_equals_nonstream":
                mode = "structural comparison"
            lines.append(f"  {row['api']} / {row['scenario_id']} / {mode} — {row['status']}")
    return lines


def recommendation(row: dict[str, Any]) -> str:
    if row["scope"] == "family":
        return "Check for model-specific coverage before drawing a conclusion."
    if (row.get("disputed") or {}).get("headline_withheld"):
        return "No verdict. Read why the results are disputed, then test your own server."
    if row["status"] == "unsupported":
        return "No scored replay. Check the recorded reason and adapter coverage."
    if row["status"] == "error":
        return "Check the replay harness before trusting this result."
    if (row["evidence"] or {}).get("basis") == "shared":
        return "Check which reference model supplied the shared fixtures before applying this result."
    if row["status"] in ("fail", "soft_pass"):
        return "Follow the fixture links and compare the affected replay modes and parser configuration."
    return "Compare your engine pin and parser settings with the replay before relying on it."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="model repository ID")
    parser.add_argument("--engine", required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--matrix", type=Path, help="local matrix.json")
    sources.add_argument("--published", action="store_true", help="fetch the public matrix")
    parser.add_argument("--summary", type=Path, help="local probe --summary-json output")
    args = parser.parse_args(argv)

    try:
        notes = probe_notes(args.summary) if args.summary else []
    except (OSError, ValueError, RecursionError):
        print("Cannot read a minimal probe summary. Supply a file from --summary-json.", file=sys.stderr)
        return 2

    try:
        source = DEFAULT_MATRIX if args.published else str(args.matrix.resolve())
        result = lookup(load_matrix(source), args.model, args.engine, page_base(source))
        if not result["model"]:
            raise LookupFailure("This query only matched a family. Supply a unique model repository ID.")
    except LookupFailure as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, ValueError, RecursionError):
        print("Cannot read the selected matrix.", file=sys.stderr)
        return 2
    print(format_table(result))
    print(recommendation(result["cells"][0]))
    for line in notes:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
