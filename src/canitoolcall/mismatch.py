"""Prefilled "Report a mismatch" issue links.

The link only opens GitHub's new-issue form with public facts from the matrix.
Nothing is sent until the reporter reviews the draft and submits it themselves.
"""

from __future__ import annotations

import re
from urllib.parse import quote, urlencode

ISSUE_FORM = "https://github.com/redd34/canitoolcall/issues/new"
TEMPLATE = "result_mismatch.yml"
FIELDS = ("fixture", "model", "family", "engine", "pin", "run_date", "status", "scope", "page")
"""Field ``id``s of ``.github/ISSUE_TEMPLATE/result_mismatch.yml``; GitHub prefills fields by ``id``."""
PARAMS = frozenset({"template", "title", *FIELDS})
MAX_VALUE = 140
"""Longest encoded value other than ``page``."""
MAX_PAGE = 400
"""Longest encoded ``page``. With every value at its limit the URL still fits in :data:`MAX_URL`."""
MAX_URL = 2000


def _fit(text: str) -> str:
    """Drop control characters and shorten ``text`` until it encodes within :data:`MAX_VALUE`."""
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    if len(quote(text, safe="")) <= MAX_VALUE:
        return text
    while text and len(quote(text + "…", safe="")) > MAX_VALUE:
        text = text[:-1]
    return text + "…"


def pin(version: str, commit: str | None) -> str:
    """The engine version as shown, with its commit unless the version already is a commit prefix."""
    return f"{version} ({commit})" if commit and not commit.startswith(version) else commit or version


def issue_url(
    *,
    family: str,
    engine: str,
    pin: str,
    run_date: str,
    status: str,
    scope: str,
    fixture: str | None = None,
    model: str | None = None,
    page: str | None = None,
) -> str:
    """A new-issue URL for the mismatch form, prefilled with the given public facts only.

    ``page`` is dropped rather than shortened if it is too long, since a cut URL is misleading.
    """
    subject = fixture or model or family
    facts = {
        "fixture": fixture,
        "model": model,
        "family": family,
        "engine": engine,
        "pin": pin,
        "run_date": run_date,
        "status": status,
        "scope": scope,
    }
    params = {"template": TEMPLATE, "title": _fit(f"[mismatch] {subject} on {engine} {pin}")}
    params.update({k: _fit(v) for k, v in facts.items() if v})
    if page and len(quote(page, safe="")) <= MAX_PAGE:
        params["page"] = page
    return f"{ISSUE_FORM}?{urlencode(params, quote_via=quote)}"
