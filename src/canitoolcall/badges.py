"""shields.io endpoint badges derived from the matrix.

``render_site`` writes one JSON file per cell of the newest version of each
engine (``badges/<engine>/<family>.json``) and one summary per engine
(``badges/<engine>.json``), in the format of
https://shields.io/badges/endpoint-badge (``schemaVersion`` 1, ``label``,
``message``, ``color``). Everything comes from the same matrix that feeds
``matrix.json``; no number is computed here that is not already there. Disputed
cases are named as such and never counted.

Each model of those cells also gets ``badges/<engine>/<family>/<model>.json``
from its ``matrix.json`` row (status, scored cases of all cases, evidence basis)
and a ``.html`` page beside it that redirects to the model page, so an embed's
link survives an engine version bump.
"""

from __future__ import annotations

import html
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from canitoolcall.lookup import DEFAULT_SITE, model_row, newest_cell
from canitoolcall.results import Status, worst_status

if TYPE_CHECKING:
    from canitoolcall.matrix import Cell, Matrix

BADGE_SITE_URL = DEFAULT_SITE
"""Site URL used in Markdown snippets when the site is built without ``--site-url``: the published site."""

STATUS_COLORS: dict[str, str] = {
    Status.PASS.value: "brightgreen",
    Status.SOFT_PASS.value: "yellowgreen",
    Status.FAIL.value: "red",
    Status.ERROR.value: "orange",
    Status.UNSUPPORTED.value: "lightgrey",
}
SCORED = (Status.PASS.value, Status.SOFT_PASS.value, Status.FAIL.value)
"""Completed parser verdicts, as in ``matrix._evidence_basis``."""


def _word(status: Status) -> str:
    return status.value.replace("_", " ")


def _message(parts: list[str], disputed: int) -> str:
    return " · ".join([*parts, *([f"{disputed} disputed"] if disputed else [])])


def _safe(part: str) -> str:
    from canitoolcall.matrix import _safe as safe

    return safe(part)


def engine_badge_path(engine: str) -> str:
    return f"badges/{_safe(engine)}.json"


def cell_badge_path(engine: str, family: str) -> str:
    return f"badges/{_safe(engine)}/{_safe(family)}.json"


def model_badge_path(engine: str, family: str, model: str) -> str:
    from canitoolcall.matrix import model_slug

    return f"badges/{_safe(engine)}/{_safe(family)}/{model_slug(model)}.json"


def model_link_path(engine: str, family: str, model: str) -> str:
    return model_badge_path(engine, family, model).removesuffix(".json") + ".html"


def cell_badge(cell: Cell) -> dict[str, Any]:
    """Endpoint JSON for one cell: ``fail · 23/54 strict pass`` or ``unsupported``.

    The headline status is the worst over supported cases; the count is strict passes
    over supported cases, so it cannot be misread as a failure rate.
    """
    if cell.withheld:
        parts = ["no verdict"]
    else:
        parts = [_word(cell.status)]
        if cell.supported:
            parts.append(f"{cell.counts[Status.PASS.value]}/{cell.supported} strict pass")
    return {
        "schemaVersion": 1,
        "label": f"{cell.family} on {cell.engine}",
        "message": _message(parts, cell.disputed_cases),
        "color": STATUS_COLORS[cell.status.value],
    }


def engine_badge(engine: str, cells: list[Cell]) -> dict[str, Any]:
    """Endpoint JSON summarising an engine's supported families, e.g. ``7/9 families pass``."""
    supported = [c for c in cells if c.status is not Status.UNSUPPORTED]
    withheld = sum(c.withheld for c in cells)
    if not supported:
        message = _message(["no verdict"], withheld) if withheld else "unsupported"
        return {"schemaVersion": 1, "label": engine, "message": message, "color": STATUS_COLORS["unsupported"]}
    passing = sum(1 for c in supported if c.status is Status.PASS)
    worst = worst_status([c.status for c in supported])
    return {
        "schemaVersion": 1,
        "label": engine,
        "message": _message([f"{passing}/{len(supported)} families pass"], withheld),
        "color": STATUS_COLORS[worst.value],
    }


def model_badge(cell: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Endpoint JSON for one model of a ``matrix.json`` cell, e.g. ``fail · 12/14 scored · direct``.

    ``12/14`` is cases with a parser verdict over all of the model's cases; the basis says whether
    those verdicts come from this model's own fixtures. A shared-only pass is blue, not green.
    Without a verified row the badge says ``unverified`` or ``no model result``, in grey.
    """
    label = f"{model.rpartition('/')[2]} on {cell['engine']}"
    row = model_row(cell, model)
    if row is None:
        message = "unverified" if cell.get("fixtures_digest_matches") is False else "no model result"
        return {"schemaVersion": 1, "label": label, "message": message, "color": STATUS_COLORS["unsupported"]}
    counts, status, basis = row["counts"], Status(row["status"]), row["evidence"]["basis"]
    scored = sum(counts.get(s, 0) for s in SCORED)
    disputed = row.get("disputed")
    left_out = sum(disputed["counts"].values()) if disputed else 0
    if disputed and disputed["headline_withheld"]:
        parts = ["no verdict"]
    else:
        parts = [_word(status), f"{scored}/{sum(counts.values())} scored", *([basis] if scored else [])]
    message = _message(parts, left_out)
    color = STATUS_COLORS[status.value]
    if basis == "shared" and status in (Status.PASS, Status.SOFT_PASS):
        color = "blue"
    return {"schemaVersion": 1, "label": label, "message": message, "color": color}


def newest_versions(matrix: Matrix) -> dict[str, str]:
    """Newest version per engine: latest ``run_at``, as ``lookup.newest_cell`` picks it (versions may be hashes)."""
    by_engine: dict[str, list[dict[str, str]]] = {}
    for c in matrix.cells:
        by_engine.setdefault(c.engine, []).append({"run_at": c.run_at, "engine_version": c.engine_version})
    return {engine: str(newest_cell(cells)["engine_version"]) for engine, cells in by_engine.items()}


def badge_files(matrix: Matrix) -> dict[str, dict[str, Any]]:
    """Site-relative path to endpoint JSON, for the newest version of every engine."""
    files: dict[str, dict[str, Any]] = {}
    for engine, version in newest_versions(matrix).items():
        cells = [c for c in matrix.cells if c.engine == engine and c.engine_version == version]
        files[engine_badge_path(engine)] = engine_badge(engine, cells)
        for cell in cells:
            files[cell_badge_path(engine, cell.family)] = cell_badge(cell)
    return files


def model_badge_files(matrix: Matrix, document: Mapping[str, Any]) -> dict[str, tuple[dict[str, Any], str]]:
    """Badge path to (endpoint JSON, site-relative page to link to) for each model of a newest cell.

    Models come from the cell's rows and ``family_info``, so a model keeps its badge (in grey) when
    its row is withdrawn, e.g. because the run's fixtures no longer match the corpus.
    """
    versions = newest_versions(matrix)
    info = document.get("family_info", {})
    files: dict[str, tuple[dict[str, Any], str]] = {}
    for cell in document["cells"]:
        engine, family = cell["engine"], cell["family"]
        if versions.get(engine) != cell["engine_version"]:
            continue
        for model in {*info.get(family, {}).get("models", []), *cell.get("models", {})}:
            row = model_row(cell, model)
            page = row["page"] if row else cell["page"]
            files[model_badge_path(engine, family, model)] = (model_badge(cell, model), page)
    return files


def _link_page(target: str) -> str:
    href = html.escape(target, quote=True)
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">'
        f'<meta http-equiv="refresh" content="0; url={href}"><title>CanIToolCall result</title></head>'
        f'<body><p><a href="{href}">Open the result</a></p></body></html>\n'
    )


def write_badges(matrix: Matrix, out_dir: Path, document: Mapping[str, Any] | None = None) -> None:
    """Write the badge files, first removing ``<out_dir>/badges`` so stale files do not linger.

    With ``document`` (the ``matrix.json`` data), also write model badges and their link pages.
    """
    shutil.rmtree(out_dir / "badges", ignore_errors=True)
    files: dict[str, dict[str, Any]] = badge_files(matrix)
    links: dict[str, str] = {}
    for rel, (data, page) in (model_badge_files(matrix, document) if document else {}).items():
        files[rel] = data
        links[rel.removesuffix(".json") + ".html"] = "../" * rel.count("/") + page
    for rel, data in files.items():
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for rel, page in links.items():
        (out_dir / rel).write_text(_link_page(page), encoding="utf-8")


def badge_markdown(path: str, alt: str, site_url: str | None = None) -> str:
    """The Markdown image snippet for a badge file at site-relative ``path``."""
    base = (site_url or BADGE_SITE_URL).rstrip("/") + "/"
    return f"![{alt}](https://img.shields.io/endpoint?url={quote(base + path, safe='')})"


def cell_snippets(matrix: Matrix, cell: Cell, site_url: str | None = None) -> dict[str, str]:
    """Markdown snippets for a cell page (empty unless the cell is on the engine's newest version)."""
    if newest_versions(matrix).get(cell.engine) != cell.engine_version:
        return {}
    return {
        "cell": badge_markdown(cell_badge_path(cell.engine, cell.family), f"{cell.family} on {cell.engine}", site_url),
        "engine": badge_markdown(engine_badge_path(cell.engine), cell.engine, site_url),
    }


def model_snippet(matrix: Matrix, cell: Cell, model: str, site_url: str | None = None) -> str | None:
    """Linked Markdown badge for a model page (None unless the cell is on the engine's newest version)."""
    if newest_versions(matrix).get(cell.engine) != cell.engine_version:
        return None
    image = badge_markdown(model_badge_path(cell.engine, cell.family, model), f"{model} on {cell.engine}", site_url)
    base = (site_url or BADGE_SITE_URL).rstrip("/") + "/"
    return f"[{image}]({base}{model_link_path(cell.engine, cell.family, model)})"
