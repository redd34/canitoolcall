"""Model attribution in CLI and MCP lookup using small, local mock matrices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from canitoolcall.cli import EXIT_OK, main
from canitoolcall.lookup import LookupFailure, check_version, format_table, lookup, page_base
from canitoolcall.mcp_server import tool_lookup

MODEL = "org/Alpha-7B"
MODEL_PAGE = "models/engine/1.0/alpha/alpha-7b.html"
FAMILY_PAGE = "cells/engine/1.0/alpha.html"


def _matrix() -> dict[str, Any]:
    empty = dict.fromkeys(("pass", "soft_pass", "fail", "error", "unsupported"), 0)
    row = {
        "status": "pass",
        "counts": {**empty, "pass": 2},
        "pass_rate": 1.0,
        "page": MODEL_PAGE,
        "evidence": {
            "basis": "shared",
            "reference_models": ["org/Alpha-3B"],
            "direct": empty.copy(),
            "shared": {**empty, "pass": 2},
        },
    }
    cell = {
        "family": "alpha",
        "engine": "engine",
        "engine_version": "1.0",
        "status": "pass",
        "counts": {"pass": 3},
        "pass_rate": 1.0,
        "run_at": "2026-01-01T00:00:00Z",
        "page": FAMILY_PAGE,
        "fixtures_digest_matches": True,
        "models": {MODEL: row},
    }
    return {
        "schema_version": "1.3",
        "families": ["alpha"],
        "family_info": {"alpha": {"name": "Alpha", "models": [MODEL, "org/Alpha-3B"]}},
        "engines": [{"name": "engine"}],
        "cells": [cell],
    }


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2", "1.3"])
def test_lookup_cli_and_mcp_evidence(version: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _matrix()
    data["schema_version"] = version
    cell = data["cells"][0]
    model = cell["models"][MODEL]
    if version == "1.0":
        del model["evidence"]
    if version in ("1.0", "1.1"):
        del cell["fixtures_digest_matches"]
    if version != "1.3":
        del model["page"]
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    args = ["lookup", MODEL, "--engine", "engine", "--matrix", str(path)]
    assert main([*args, "--json"]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    # The two lookups can fall on either side of a second.
    assert tool_lookup(str(path), MODEL, "engine") | {"freshness_checked_at": result["freshness_checked_at"]} == result
    (row,) = result["cells"]
    assert row["scope"] == "model" and row["status"] == "pass" and row["counts"] == model["counts"]
    assert row["engine_version"] == "1.0" and row["run_at"] == cell["run_at"]
    assert row["fixtures_digest_matches"] == cell.get("fixtures_digest_matches")
    assert row["evidence"] == model.get("evidence")
    assert row["page_scope"] == ("model" if version == "1.3" else "family")
    assert row["url"] == (tmp_path.resolve() / model.get("page", FAMILY_PAGE)).as_uri()
    assert main(args) == EXIT_OK
    text = capsys.readouterr().out
    assert "2026-01-01" in text and "pass=2" in text
    assert ("unknown" if version == "1.0" else "only from other reference models") in text
    assert ("family page" in text) == (version != "1.3")


@pytest.mark.parametrize("matches", [True, False])
def test_family_pass_is_qualified_when_model_evidence_is_absent_or_unverified(matches: bool) -> None:
    data = _matrix()
    cell = data["cells"][0]
    cell["fixtures_digest_matches"] = matches
    if matches:
        del cell["models"][MODEL]
    # Even stale rows in a contradictory document must not override an explicit digest mismatch.
    result = lookup(data, MODEL)
    (row,) = result["cells"]
    assert row["scope"] == row["page_scope"] == "family"
    assert row["evidence"] is None and row["counts"] == cell["counts"] and row["url"].endswith(FAMILY_PAGE)
    text = format_table(result)
    assert "no verdict for this model" in text
    assert ("Unverified fixtures" in text) != matches


@pytest.mark.parametrize(
    "bad", [None, "", "../a", "/a", "//host/page", "https://host/a", "a\\..\\b", "%2e%2e/b", "\x00../x"]
)
def test_reject_unsafe_model_page(bad: object) -> None:
    data = _matrix()
    data["cells"][0]["models"][MODEL]["page"] = bad
    with pytest.raises(LookupFailure, match="outside the site"):
        check_version(data)


@pytest.mark.parametrize("bad", [{"basis": "direct"}, {"reference_models": []}, {"direct": {"pass": True}}])
def test_reject_invalid_model_evidence(bad: dict[str, object]) -> None:
    data = _matrix()
    data["cells"][0]["models"][MODEL]["evidence"].update(bad)
    with pytest.raises(LookupFailure, match="evidence"):
        check_version(data)


def test_lookup_link_omits_matrix_credentials() -> None:
    source = "HTTPS://user:example@example.org/site/matrix.json?token=example#section"
    result = lookup(_matrix(), MODEL, base_url=page_base(source))
    assert result["cells"][0]["url"] == "https://example.org/site/" + MODEL_PAGE


def test_lookup_report_url_links_only_public_pages(tmp_path: Path) -> None:
    from urllib.parse import parse_qs, urlsplit

    from canitoolcall.lookup import DEFAULT_SITE
    from canitoolcall.mismatch import PARAMS

    def facts(base: str, query: str = MODEL) -> dict[str, str]:
        (row,) = lookup(_matrix(), query, base_url=base)["cells"]
        params = parse_qs(urlsplit(row["report_url"]).query, strict_parsing=True)
        assert set(params) <= PARAMS
        return {k: v[0] for k, v in params.items()}

    public = facts(DEFAULT_SITE)
    assert public == {
        "template": "result_mismatch.yml",
        "title": f"[mismatch] {MODEL} on engine 1.0",
        "model": MODEL,
        "family": "alpha",
        "engine": "engine",
        "pin": "1.0",
        "run_date": "2026-01-01",
        "status": "pass",
        "scope": "model, shared evidence",
        "page": DEFAULT_SITE + MODEL_PAGE,
    }
    assert facts(DEFAULT_SITE, "alpha")["scope"] == "family"
    # A local or private matrix location never reaches the draft.
    for base in (page_base(str(tmp_path / "matrix.json")), "https://internal.example/matrix/"):
        assert "page" not in facts(base)
