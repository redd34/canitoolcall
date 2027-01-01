"""Turn a client's tool-call parse error into a diagnostic that links parser replay evidence.

Call :func:`diagnose` from the error path where your client rejects a malformed or
missing tool call. It returns the original error plus what the matrix says about
this model on this engine. It never raises and never contacts the inference server,
so a missing or unreadable matrix leaves the user with the bare error.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from canitoolcall.lookup import DEFAULT_MATRIX, LookupFailure, clean, load_matrix, lookup, page_base, resolve

FOOTER = "This is offline parser replay. It does not test the model, your server or its settings."


@dataclass
class Diagnostic:
    """``text`` is ready to show. ``data`` is for logs and UIs; ``outcome`` says which case applied."""

    text: str
    outcome: str
    data: dict[str, Any] = field(default_factory=dict)


# Load once per source. Failures are not cached, so a later error retries.
_load = functools.lru_cache(maxsize=4)(load_matrix)


def _version(text: str) -> str:
    return text.strip().lower().removeprefix("v").split("+")[0]


def same_version(running: str, pin: str) -> bool:
    """Equal versions, ignoring a leading ``v`` and a local ``+build`` label. Commit hashes may be abbreviated."""
    a, b = _version(running), _version(pin)
    hashes = all(re.fullmatch(r"[0-9a-f]{7,40}", v) for v in (a, b))
    return a == b or (hashes and (a.startswith(b) or b.startswith(a)))


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {status}" for status, n in counts.items() if n) or "no cases"


def _evidence_line(cell: dict[str, Any], model: str) -> str:
    evidence = cell["evidence"] or {}
    others = [m for m in evidence.get("reference_models", []) if m != model]
    basis = evidence.get("basis")
    if basis == "direct":
        return "The scored fixtures were written for this model."
    if basis == "shared":
        return f"Shared-format evidence only: the scored fixtures came from {', '.join(others)}, not {model}."
    if basis == "mixed":
        return f"Mixed evidence: some fixtures are for this model, others for {', '.join(others)}."
    return "The matrix does not say which model the fixtures came from."


def _status_line(cell: dict[str, Any]) -> str:
    status, counts = cell["status"], cell["counts"]
    if status == "fail":
        return f"{counts.get('fail', 0)} replayed fixtures failed. The page names them and the affected stream modes."
    if status == "soft_pass":
        return "The parser output matched only after normalisation (whitespace or argument types)."
    if status == "error":
        return "The replay harness errored, so this result is not a parser verdict."
    return "The replayed parser passed. Check parser flags and the chat template next: a pass rules out neither."


def _version_line(running: str | None, pin: str) -> tuple[str, bool | None]:
    if running is None:
        return f"Your engine version is unknown. This result is for {pin}.", None
    if same_version(running, pin):
        return f"Your engine version matches the tested pin {pin}.", True
    return f"You run {clean(running)} but this result is for {pin}. The parser code may differ.", False


def diagnose(
    error: str,
    *,
    engine: str,
    model: str,
    matrix: str,
    engine_version: str | None = None,
    timeout: float = 3.0,
) -> Diagnostic:
    """Explain a tool-call error with the newest replay of ``model`` on ``engine`` in ``matrix``.

    ``matrix`` is a local path or an http(s) URL chosen by the operator: only that file is
    fetched. Keep ``timeout`` short because this runs while the user waits for an answer.
    """
    try:
        return _explain(error, engine, model, matrix, engine_version, timeout)
    except Exception:  # a diagnostic must never break the client's error path
        return Diagnostic(error, "unavailable")


def _explain(
    error: str, engine: str, model: str, matrix: str, engine_version: str | None, timeout: float
) -> Diagnostic:
    data = _load(matrix, timeout)  # LookupFailure here means "unavailable", handled by the caller
    if engine.lower() not in {str(e["name"]).lower() for e in data["engines"]}:
        note = f"CanIToolCall has no replays for the engine {clean(engine)!r}."
        return Diagnostic(f"{error}\n{note}", "unknown_engine")
    try:
        repo = resolve(data, model)[2]
    except LookupFailure:
        repo = None
    if repo is None:  # unknown, ambiguous or only a family name: do not guess a model
        note = f"CanIToolCall has no record of the model {clean(model)!r}, so it cannot say which parser applies."
        return Diagnostic(f"{error}\n{note}", "unknown_model")
    try:
        result = lookup(data, model, engine, page_base(matrix))
    except LookupFailure:  # the model's family was never replayed on this engine
        note = f"CanIToolCall has no replay of {clean(repo)} on {clean(engine)}."
        return Diagnostic(f"{error}\n{note}", "no_replay")

    cell = result["cells"][0]
    pin = f"{cell['engine']} {cell['engine_version']}"
    asked = result.get("alias", {}).get("repo", result["model"])  # an alias repo shares a tested model's template
    head = f"CanIToolCall replay of {result['model']} on {pin} ({cell['run_at'][:10]}): "
    version, matches = _version_line(engine_version, cell["engine_version"])
    if cell["scope"] == "family":
        outcome = "family_only"
        body = [
            head + f"no result for this model, only for the {result['family']} family.",
            "A family result gives no verdict for this model.",
        ]
    elif (cell.get("disputed") or {}).get("headline_withheld"):
        outcome = "disputed"
        body = [
            head + "no verdict, because the project disputes its own results.",
            *(clean(r["reason"]) for r in cell["disputed"]["reasons"]),
        ]
    elif cell["status"] == "unsupported":
        outcome = "unsupported"
        body = [
            head + f"no scored replay ({_counts(cell['counts'])}).",
            "The engine produced no parser verdict for these fixtures. The page records the reason.",
        ]
    else:
        outcome = cell["status"]
        body = [head + f"{cell['status']} ({_counts(cell['counts'])}).", _evidence_line(cell, asked)]
        body.append(_status_line(cell))
        if left_out := sum((cell.get("disputed") or {}).get("counts", {}).values()):
            body.append(f"{left_out} more results are disputed and not counted. The page says why.")
    text = "\n".join([error, *body, version, f"Evidence: {cell['url']}", FOOTER])
    return Diagnostic(text, outcome, {"family": result["family"], "version_matches": matches, "cell": cell})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="model repository ID the client is serving")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--engine-version", help="the engine version the client runs, if known")
    parser.add_argument("--error", default="Tool call could not be parsed.", help="the client's original error")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--matrix", help="local matrix.json path or URL")
    sources.add_argument("--published", action="store_true", help="fetch the public matrix")
    parser.add_argument("--json", action="store_true", help="print the structured diagnostic")
    args = parser.parse_args(argv)
    found = diagnose(
        args.error,
        engine=args.engine,
        model=args.model,
        matrix=DEFAULT_MATRIX if args.published else args.matrix,
        engine_version=args.engine_version,
    )
    print(json.dumps(asdict(found), indent=2) if args.json else found.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
