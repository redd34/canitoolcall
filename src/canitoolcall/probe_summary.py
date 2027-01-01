"""Minimal probe results for sharing. Keep standalone for the GitHub Action."""

from __future__ import annotations

from typing import Any

# The Action can run a different CLI release. Only publish identifiers we know,
# never arbitrary strings supplied by an older or custom build.
SCENARIO_IDS = (
    "single-call",
    "parallel-calls",
    "no-call",
    "nested-args",
    "unicode-args",
    "empty-args",
    "forced-tool-choice",
    "tool-result-followup",
    "call-id-roundtrip",
    "reasoning-then-call",
)
_STATUSES = ("pass", "fail", "error", "skip")


def summary_report(report: dict[str, Any]) -> dict[str, Any]:
    """Project a detailed report onto a fixed vocabulary without copying any free text.

    Validate already-minimal reports too. Errors must be safe to print in CI logs.
    """
    if not isinstance(report, dict) or report.get("schema_version", "1.0") != "1.0":
        raise ValueError("Invalid probe report or unsupported summary version")
    rows = report.get("outcomes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing probe outcomes")

    # Only early Chat-only releases omitted the API. Never guess for newer reports.
    legacy = "schema_version" not in report and report.get("canitoolcall_version") in ("0.1.0", "0.1.1", "0.2.0")
    counts = dict.fromkeys(_STATUSES, 0)
    outcomes = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid probe outcome")
        scenario = row.get("scenario_id")
        api = row.get("api", "chat" if legacy else None)
        stream = row.get("stream")
        check = row.get("check")
        status = row.get("status")
        if (
            scenario not in SCENARIO_IDS
            or api not in ("chat", "responses")
            or not isinstance(stream, bool)
            or check not in ("scenario", "stream_equals_nonstream")
            or (check == "stream_equals_nonstream" and not stream)
            or status not in _STATUSES
        ):
            raise ValueError("Invalid probe outcome fields")
        identity = (scenario, api, stream, check)
        if identity in seen:
            raise ValueError("Duplicate probe outcome")
        seen.add(identity)
        counts[status] += 1
        outcomes.append({"scenario_id": scenario, "api": api, "stream": stream, "check": check, "status": status})

    supplied = report.get("summary")
    if not isinstance(supplied, dict) or supplied != counts or any(type(n) is not int for n in supplied.values()):
        raise ValueError("Probe summary does not match its outcomes")
    return {"schema_version": "1.0", "summary": counts, "outcomes": outcomes}
