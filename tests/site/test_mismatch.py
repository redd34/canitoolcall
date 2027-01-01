"""Prefilled mismatch-report links (``canitoolcall.mismatch``)."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from canitoolcall.mismatch import FIELDS, ISSUE_FORM, MAX_PAGE, MAX_URL, MAX_VALUE, PARAMS, TEMPLATE, issue_url, pin

FORM = Path(__file__).parents[2] / ".github" / "ISSUE_TEMPLATE" / TEMPLATE


def decode(url: str) -> dict[str, str]:
    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path, parts.fragment) == (
        "https",
        "github.com",
        "/redd34/canitoolcall/issues/new",
        "",
    )
    query = parse_qs(parts.query, keep_blank_values=True, strict_parsing=True)
    assert set(query) <= PARAMS
    assert all(len(v) == 1 for v in query.values())
    return {k: v[0] for k, v in query.items()}


def test_awkward_ids_decode_to_the_exact_public_facts() -> None:
    facts = {
        "fixture": "fam/a b&c=d#e%f+g?h/é—ü",
        "model": "Org/Model+v2 (β)&x=1#y",
        "family": "qwen3-hermes",
        "engine": "vllm",
        "pin": "0.34.0 (abc123def4567890)",
        "run_date": "2026-12-17",
        "status": "soft pass",
        "scope": "fixture, shared format (reference Org/Other)",
        "page": "https://redd34.github.io/canitoolcall/cells/vllm/0.34.0/fam.html#f-fam-a-b",
    }
    url = issue_url(**facts)
    assert " " not in url and "#" not in url and "é" not in url
    decoded = decode(url)
    assert decoded == {
        "template": TEMPLATE,
        "title": f"[mismatch] {facts['fixture']} on vllm {facts['pin']}",
        **facts,
    }


def test_missing_facts_are_omitted_and_page_is_never_cut() -> None:
    url = issue_url(
        family="f", engine="e", pin="1", run_date="d", status="pass", scope="family", page="x" * (MAX_PAGE + 1)
    )
    decoded = decode(url)
    assert set(decoded) == {"template", "title", "family", "engine", "pin", "run_date", "status", "scope"}
    assert decoded["title"] == "[mismatch] f on e 1"


def test_hostile_values_stay_short_and_single_line() -> None:
    long = "ü\n\x1b" * 400
    url = issue_url(
        family=long, engine=long, pin=long, run_date=long, status=long, scope=long, fixture=long, model=long, page=long
    )
    assert len(url) <= MAX_URL
    for key, value in decode(url).items():
        assert not re.search(r"[\x00-\x1f\x7f]", value), key
        if key != "template":
            assert value.endswith("…")


def test_issue_form_fields_match_the_prefilled_ids() -> None:
    form = FORM.read_text(encoding="utf-8")
    ids = re.findall(r"^\s+id: (\S+)$", form, flags=re.M)
    assert set(FIELDS) <= set(ids)
    assert "observed" in ids  # free text for what the reporter saw
    assert "private" in form and "API keys" in form
    # Labels in a query need triage rights, so the form applies them.
    assert 'labels: ["triage"]' in form
    assert len(ISSUE_FORM) + MAX_PAGE + (MAX_VALUE + 10) * len(PARAMS) - MAX_VALUE < MAX_URL


def test_pin_shows_the_commit_once() -> None:
    assert pin("0.34.0", "abc123") == "0.34.0 (abc123)"
    assert pin("7af39318", "7af393188def") == "7af393188def"
    assert pin("1.0", None) == "1.0"
