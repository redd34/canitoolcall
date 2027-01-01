"""``canitoolcall lookup``: answer "does family X parse on engine Y?" from a ``matrix.json``.

The source is the published matrix by default, or a local file or URL given
with ``--matrix``. Only the standard library is used for HTTP, with a timeout.
The schema is ``spec/matrix.schema.json``; this reader accepts schema major
version 1 and rejects anything else.
"""

from __future__ import annotations

import http.client
import json
import re
import ssl
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from os.path import commonprefix
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from canitoolcall.adapters import engine_name
from canitoolcall.disputes import SCORED
from canitoolcall.matrix import (
    ALIAS_FIELDS,
    ATTEMPT_OUTCOMES,
    DISPUTED_LABEL,
    STALE_AFTER_HOURS,
    _date,
    _evidence_basis,
    _natural_key,
    _parse_time,
    _pct,
    _utc_iso,
    freshness_status,
    newest_test_times,
    row_status_label,
)
from canitoolcall.mismatch import issue_url, pin
from canitoolcall.results import REASON_CODES, Status

DEFAULT_SITE = "https://redd34.github.io/canitoolcall/"
DEFAULT_MATRIX = DEFAULT_SITE + "matrix.json"
SUPPORTED_MAJOR = 1
TIMEOUT = 15.0
MAX_BYTES = 20 * 1024 * 1024
MIN_PARTIAL = 3
"""Shortest query (after normalising) allowed to match by substring."""
MAX_CANDIDATES = 10
MAX_SHOWN_FAILING = 5
"""Failing fixture IDs in the text table; the JSON has up to ``matrix.MAX_FAILING``."""
_QUANT = re.compile(
    r"(?<![a-z0-9])(?:gguf|ggml|awq|gptq|exl[23]|mlx|bnb|nf4|nvfp4|mxfp4|fp[48]|int[48]|w\d+a\d+|\d+bit"
    r"|i?q\d+(?:_[a-z0-9]+)*|b?f16|latest)(?![a-z0-9])"
)
"""Quantization, conversion and runtime-tag words that a Hugging Face repo ID of the original model lacks.

The site's model finder uses the same pattern, so it must also be valid in JavaScript."""
_KEYED = (
    "The matrix is keyed by Hugging Face repo ID, and lookup does not guess which repo a runtime tag or "
    "quantized build came from"
)
NEW_FAMILY = "https://github.com/redd34/canitoolcall/issues/new?template=model_family_request.yml"
CERT_HINT = (
    "This Python may have no CA certificates. On macOS, run its 'Install Certificates.command', "
    "or set SSL_CERT_FILE=/etc/ssl/cert.pem."
)
SAME_TEMPLATE = "same template"
"""``matched_by`` of a repo that the alias table matched to a tested model."""


class LookupFailure(Exception):
    """A user-facing failure (bad source, unknown name, unsupported schema).

    The message is passed through :func:`clean`, so text that came from a
    hostile matrix.json (a family slug, an engine name, the source) can never
    put control characters on the terminal, whichever ``raise`` built it.
    """

    def __init__(self, message: object) -> None:
        super().__init__(clean(message))


_STATUSES = frozenset(s.value for s in Status)


def clean(text: object) -> str:
    """Make a string from a (possibly hostile) matrix.json safe to print.

    Control characters (C0, DEL, C1, including ESC), format characters such as
    bidi overrides, lone surrogates, and line/paragraph separators become visible ``\\xNN`` or
    ``\\uNNNN`` escapes.
    """
    out = []
    for ch in str(text):
        if unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp"):
            out.append(f"\\x{ord(ch):02x}" if ord(ch) < 0x100 else f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def is_url(source: str) -> bool:
    """True for an http(s) URL (scheme matched case-insensitively). Raises ValueError on a malformed URL."""
    return urlsplit(source).scheme in ("http", "https")


def page_base(source: str) -> str:
    """What cell ``page`` paths are relative to: the URL's directory, or the local file's directory as a URI."""
    if not is_url(source):
        return Path(source).resolve().parent.as_uri().removesuffix("/") + "/"
    # Matrix fetch credentials belong to the operator, never to links returned to a caller.
    parts = urlsplit(source)
    public = parts._replace(netloc=parts.netloc.rpartition("@")[2], query="", fragment="")
    return urljoin(public.geturl(), ".")


def newest_cell(cells: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The most recently run cell: latest ``run_at``, ties broken by version (naturally sorted, then as text).

    Versions can be commit hashes (llama.cpp, Ollama), so they never decide on their own.
    """
    return max(
        cells,
        key=lambda c: (
            _parse_time(str(c["run_at"])),
            _natural_key(str(c["engine_version"])),
            str(c["engine_version"]),
        ),
    )


def load_matrix(source: str, timeout: float = TIMEOUT) -> dict[str, Any]:
    """Read and version-check a matrix.json from a path or an http(s) URL."""
    try:
        if is_url(source):
            req = urllib.request.Request(source, headers={"User-Agent": "canitoolcall-lookup"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(MAX_BYTES + 1)
        else:
            with open(source, "rb") as fh:
                raw = fh.read(MAX_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", e)
        no_issuer = isinstance(reason, ssl.SSLCertVerificationError) and getattr(reason, "verify_code", None) == 20
        hint = f". {CERT_HINT}" if no_issuer else ""
        raise LookupFailure(f"cannot read {clean(source)}: {clean(reason)}{hint}") from e
    if len(raw) > MAX_BYTES:
        raise LookupFailure(f"{clean(source)} is larger than {MAX_BYTES} bytes")
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise LookupFailure(f"{clean(source)} is not valid JSON: {clean(e)}") from e
    check_version(data, source)
    return data  # type: ignore[no-any-return]


def check_version(data: Any, source: str = "matrix.json") -> None:
    """Validate the schema version and the shape of everything ``lookup`` reads."""
    source = clean(source)
    if not isinstance(data, dict):
        raise LookupFailure(f"{source} is not a matrix.json object")
    if "schema_version" not in data:
        raise LookupFailure(
            f"{source} has no schema_version: it was built by canitoolcall < 0.3, before matrix.json was "
            "versioned. The published site is rebuilt nightly, so the default source works from the first "
            "nightly after a release containing `lookup`; until then pass --matrix with a newer matrix.json."
        )
    version = data["schema_version"]
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+", version):
        raise LookupFailure(f"{source} has an unusable schema_version ({clean(repr(version))})")
    major = int(version.split(".")[0])
    if major != SUPPORTED_MAJOR:
        raise LookupFailure(
            f"{source} has schema_version {clean(version)}, but this canitoolcall understands "
            f"major version {SUPPORTED_MAJOR}; "
            "upgrade canitoolcall"
        )
    for key in ("families", "engines", "cells"):
        if not isinstance(data.get(key), list):
            raise LookupFailure(f"{source} is malformed: {key!r} is missing or not a list")
    if not all(isinstance(f, str) for f in data["families"]):
        raise LookupFailure(f"{source} is malformed: 'families' must be strings")
    info = data.get("family_info", {})
    if not isinstance(info, dict) or not all(
        isinstance(f, dict)
        and isinstance(f.get("models", []), list)
        and all(isinstance(m, str) for m in f.get("models", []))
        for f in info.values()
    ):
        raise LookupFailure(f"{source} is malformed: invalid family_info model list")
    aliases = data.get("aliases", [])
    if not isinstance(aliases, list) or not all(
        isinstance(a, dict) and all(isinstance(a.get(k), str) and a[k] for k in ALIAS_FIELDS) for a in aliases
    ):
        raise LookupFailure(f"{source} is malformed: invalid aliases")
    findings = data.get("findings", [])
    if not isinstance(findings, list) or not all(
        isinstance(f, dict) and all(isinstance(f.get(k), str) for k in ("id", "title", "page")) for f in findings
    ):
        raise LookupFailure(f"{source} is malformed: invalid findings")
    for f in findings:
        _check_page(f["page"], source)
    for e in data["engines"]:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            raise LookupFailure(f"{source} is malformed: an engine entry has no string name")
        if not isinstance(e.get("run_finished_at", ""), str):
            raise LookupFailure(f"{source} is malformed: an engine's run_finished_at is not a string")
        came_out = e.get("version_date")
        if "version_date" in e and not (
            isinstance(came_out, dict) and all(isinstance(came_out.get(k), str) for k in ("kind", "date"))
        ):
            raise LookupFailure(f"{source} is malformed: an engine's version_date needs a kind and a date")
    if "generated_at" in data and not isinstance(data["generated_at"], str):
        raise LookupFailure(f"{source} is malformed: generated_at is not a string")
    if "freshness" in data:
        _check_freshness(data["freshness"], source)
    for c in data["cells"]:
        _check_cell(c, source)


def _check_cell(c: Any, source: str) -> None:
    if not isinstance(c, dict):
        raise LookupFailure(f"{source} is malformed: a cell is not an object")
    for key in ("family", "engine", "engine_version", "run_at", "page"):
        if not isinstance(c.get(key), str):
            raise LookupFailure(f"{source} is malformed: a cell has no string {key!r}")
    _check_result(c, source)
    _check_page(c["page"], source)
    if "fixtures_digest_matches" in c and not isinstance(c["fixtures_digest_matches"], bool):
        raise LookupFailure(f"{source} is malformed: fixtures_digest_matches must be a boolean")
    models = c.get("models", {})
    if not isinstance(models, dict):
        raise LookupFailure(f"{source} is malformed: a cell's models is not an object")
    for m in models.values():
        if not isinstance(m, dict):
            raise LookupFailure(f"{source} is malformed: a per-model result is not an object")
        _check_result(m, source)
        if "page" in m:
            _check_page(m["page"], source)
        if "evidence" in m:
            _check_evidence(m["evidence"], m.get("counts", {}), source)


def _check_freshness(fr: Any, source: str) -> None:
    hours = fr.get("stale_after_hours") if isinstance(fr, dict) else None
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not hours > 0:
        raise LookupFailure(f"{source} is malformed: freshness needs a positive stale_after_hours")
    engines = fr.get("engines")
    if not isinstance(engines, dict):
        raise LookupFailure(f"{source} is malformed: freshness engines is not an object")
    for rec in engines.values():
        if (
            not isinstance(rec, dict)
            or not all(isinstance(rec.get(k), (str, type(None))) for k in ("last_tested_at", "last_attempted_at"))
            or rec.get("last_attempt") not in (*ATTEMPT_OUTCOMES, None)
        ):
            raise LookupFailure(f"{source} is malformed: invalid engine freshness")


def engine_freshness(data: Mapping[str, Any], now: datetime) -> tuple[int | float, dict[str, dict[str, Any]]]:
    """``(stale_after_hours, {engine: freshness})`` with each status recomputed at ``now``.

    Last tested always comes from the runs (``engines[].run_finished_at`` and ``cells[].run_at``),
    so a matrix without ``freshness`` (before 1.4) still gets an honest age; its attempt fields stay unknown.
    """
    fr = data.get("freshness") or {}
    hours: int | float = fr.get("stale_after_hours", STALE_AFTER_HOURS)
    runs = [(e["name"], e["run_finished_at"]) for e in data["engines"] if "run_finished_at" in e]
    tested = newest_test_times([*runs, *((c["engine"], c["run_at"]) for c in data["cells"])])
    recorded: Mapping[str, Any] = fr.get("engines") or {}
    out = {}
    for name in sorted(tested.keys() | recorded.keys()):
        rec = recorded.get(name) or {}
        out[clean(name)] = {
            "status": freshness_status(tested.get(name), now, hours),
            "last_tested_at": None if name not in tested else clean(tested[name]),
            "last_attempted_at": None if rec.get("last_attempted_at") is None else clean(rec["last_attempted_at"]),
            "last_attempt": rec.get("last_attempt"),
        }
    return hours, out


def _check_page(page: Any, source: str) -> None:
    # The generator writes plain site-relative paths. Reject percent escapes as well
    # as literal traversal: both web clients and file URL readers may decode them.
    if (
        not isinstance(page, str)
        or not page.strip()
        or page != page.strip()
        or ord(page[0]) < 32  # urljoin strips leading C0 controls before resolving the path
        or any(c in page for c in "\\%:?#\r\n\t")
        or any(part.strip() in ("", ".", "..") for part in page.split("/"))
    ):
        raise LookupFailure(f"{source} has a page outside the site ({page!r})")


def _check_evidence(evidence: Any, counts: Mapping[str, int], source: str) -> None:
    if not isinstance(evidence, dict):
        raise LookupFailure(f"{source} is malformed: model evidence must be an object")
    refs = evidence.get("reference_models")
    if not isinstance(refs, list) or not refs or not all(isinstance(m, str) and m for m in refs):
        raise LookupFailure(f"{source} is malformed: missing model evidence references")
    for kind in ("direct", "shared"):
        bucket = evidence.get(kind)
        if not isinstance(bucket, dict) or not _STATUSES.issubset(bucket) or not _valid_counts(bucket):
            raise LookupFailure(f"{source} is malformed: invalid {kind} evidence counts")
    direct, shared = evidence["direct"], evidence["shared"]
    if evidence.get("basis") != _evidence_basis(direct, shared):
        raise LookupFailure(f"{source} is malformed: inconsistent model evidence basis")
    if any(direct[k] + shared[k] != counts.get(k, 0) for k in _STATUSES):
        raise LookupFailure(f"{source} is malformed: model evidence counts disagree with totals")


def _valid_counts(counts: Any) -> bool:
    return isinstance(counts, dict) and all(type(v) is int and v >= 0 for v in counts.values())


def _check_result(r: Mapping[str, Any], source: str) -> None:
    """``status``, ``pass_rate`` and ``counts`` of a cell or of one of its per-model results."""
    if not isinstance(r.get("status"), str) or r["status"] not in _STATUSES:
        raise LookupFailure(f"{source} has a cell with unknown status {clean(repr(r.get('status')))}")
    rate = r.get("pass_rate")
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))):
        raise LookupFailure(f"{source} is malformed: pass_rate must be a number or null")
    counts = r.get("counts", {})
    if not _valid_counts(counts):
        raise LookupFailure(f"{source} is malformed: counts must map names to integers")
    reasons = r.get("unsupported_reasons", [])
    if (
        not isinstance(reasons, list)
        or not all(
            isinstance(x, dict)
            and isinstance(x.get("code"), str)
            and isinstance(x.get("reason"), (str, type(None)))
            and type(x.get("count")) is int
            and x["count"] > 0
            for x in reasons
        )
        or ("unsupported_reasons" in r and sum(x["count"] for x in reasons) != counts.get("unsupported", 0))
    ):
        raise LookupFailure(f"{source} is malformed: invalid unsupported_reasons")
    if "disputed" in r:
        _check_disputed(r["disputed"], source)
    failing = r.get("failing_fixtures", [])
    if not isinstance(failing, list) or not all(isinstance(i, str) for i in failing):
        raise LookupFailure(f"{source} is malformed: failing_fixtures must be a list of fixture IDs")
    found = r.get("findings", [])
    if not isinstance(found, list) or not all(isinstance(i, str) for i in found):
        raise LookupFailure(f"{source} is malformed: a result's findings must be a list of IDs")


def _check_disputed(d: Any, source: str) -> None:
    reasons = d.get("reasons") if isinstance(d, dict) else None
    if (
        not isinstance(d, dict)
        or not isinstance(d.get("headline_withheld"), bool)
        or not _valid_counts(d.get("counts"))
        or not d["counts"].keys() <= {s.value for s in SCORED}
        or not any(d["counts"].values())
        or not isinstance(reasons, list)
        or not reasons
        or not all(
            isinstance(x, dict)
            and all(isinstance(x.get(k), str) for k in ("id", "reason", "url"))
            and x["url"].startswith("https://")
            and type(x.get("count")) is int
            and x["count"] > 0
            for x in reasons
        )
    ):
        raise LookupFailure(f"{source} is malformed: invalid disputed results")


def _disputed(r: Mapping[str, Any]) -> dict[str, Any] | None:
    """What was left out of ``counts`` and why; None when nothing is disputed (or before schema 1.5)."""
    d = r.get("disputed")
    if d is None:
        return None
    return {
        "counts": {clean(k): v for k, v in d["counts"].items()},
        "headline_withheld": d["headline_withheld"],
        "reasons": [
            {"id": clean(x["id"]), "count": x["count"], "reason": clean(x["reason"]), "url": clean(x["url"])}
            for x in d["reasons"]
        ],
    }


def _unsupported(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Why cases are unsupported. Before schema 1.4 the matrix has no reasons, so they are unknown."""
    if "unsupported_reasons" not in r:
        n = r.get("counts", {}).get("unsupported", 0)
        return [{"code": "unknown", "reason": None, "count": n}] if n else []
    return [
        {
            "code": x["code"] if x["code"] in REASON_CODES else "unknown",
            "reason": None if x["reason"] is None else clean(x["reason"]),
            "count": x["count"],
        }
        for x in r["unsupported_reasons"]
    ]


def _norm(text: str) -> str:
    """Lowercase, without punctuation, except what keeps numbers apart: ``qwen3.8`` is not ``qwen3 8b``."""
    text = re.sub(r"(?<!\d)\.|\.(?!\d)|[^a-z0-9.]+", " ", text.lower())
    return re.sub(r"(?<!\d) +| +(?!\d)", "", text)


def _name(repo: str) -> str:
    """The normalised name of a repo ID, without its organisation."""
    return _norm(repo.rsplit("/", 1)[-1])


def _spellings(query: str) -> str:
    """A pattern for the normalised names that ``query`` can mean: ``glm-4-5`` is GLM-4.5, ``qwen3.8b`` not Qwen3-8B."""
    return re.escape(query).replace(r"\ ", "[ .]")


def _contains(text: str, part: str) -> bool:
    """Whether the name ``text`` contains the query ``part`` without cutting a version number in two."""
    before = r"(?<!\d)(?<!\d\.)" if part[:1].isdigit() else ""
    after = r"(?!\.?\d)" if part[-1:].isdigit() else ""
    return bool(part) and re.search(before + _spellings(part) + after, text) is not None


def _repo_id(query: str) -> str:
    """``query`` without a Hugging Face URL around the repo ID, or without the scheme of another URL."""
    url = re.match(r"(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/\s]+/[^/\s?#]+)", query.strip(), re.I)
    return url[1] if url else re.sub(r"^https?://", "", query.strip(), flags=re.I)


def _listed(data: Mapping[str, Any], repo: str) -> str:
    """``repo``, or the only listed repo ID that it spells with another separator for the version dot."""
    repos = {*_models(data.get("family_info") or {}, lambda m: True), *(a["repo"] for a in data.get("aliases", []))}
    q = _norm(repo)
    if any(q in {_norm(r), _name(r)} for r in repos):
        return repo
    found = [r for r in repos if any(re.fullmatch(_spellings(q), name) for name in (_norm(r), _name(r)))]
    return found[0] if len(found) == 1 else repo


def resolve_family(data: Mapping[str, Any], query: str) -> tuple[str, str]:
    """Map a slug, family name or model name to a family slug; returns ``(slug, how)``."""
    slug, how, _ = resolve(data, query)
    return slug, how


def resolve(data: Mapping[str, Any], query: str) -> tuple[str, str, str | None]:
    """Map a slug, family name or model name to ``(slug, how, model)``.

    ``model`` is the tested repo ID when the query named exactly one model, else None.
    Matching order: exact slug; family display name; a model repo ID (full or
    the part after ``org/``) from ``family_info``, then from ``aliases``, where
    a separator can stand for the version dot if nothing else matches; then a
    unique part of a slug or display name (only for queries of at least
    ``MIN_PARTIAL`` characters). Part of a model name never resolves: the failure
    lists the repos it could mean. Case-insensitive throughout.
    """
    families: list[str] = list(data["families"])
    info: Mapping[str, Any] = data.get("family_info") or {}
    repo = _repo_id(query)
    q = _norm(repo)
    if not q:
        raise LookupFailure("empty family or model name")

    for slug in families:
        if _norm(slug) == q:
            return slug, "family slug", None
    for slug in families:
        if _norm(str(info.get(slug, {}).get("name", ""))) == q:
            return slug, "family name", None

    if ":" in repo:  # a repo ID never has one; normalising would turn qwen3:8b into Qwen/Qwen3-8B
        raise _unknown(data, query, "a runtime tag (Ollama-style name:tag)")

    q = _norm(_listed(data, repo))

    def is_model(m: str) -> bool:
        return q in {_norm(m), _name(m)}

    exact = [slug for slug in families if any(is_model(m) for m in info.get(slug, {}).get("models", []))]
    if len(exact) == 1:
        models = sorted(m for m in info[exact[0]]["models"] if is_model(m))
        if len(models) > 1:
            raise LookupFailure(f"{query!r} matches several models; pass one Hugging Face repo ID: {_list(models)}")
        return exact[0], "model name", models[0]
    if len(exact) > 1:
        raise _ambiguous(query, exact, _models(info, is_model))
    if (alias := find_alias(data, query)) is not None:
        for slug in families:
            if alias["model"] in info.get(slug, {}).get("models", []):
                return slug, SAME_TEMPLATE, alias["model"]

    if "/" not in repo and len(q) >= MIN_PARTIAL:  # a name with an organisation is a whole repo ID
        slugs = [slug for slug in families if _contains(_norm(slug), q)]
        if len(slugs) == 1:
            return slugs[0], "partial match", None
        models = _models(info, lambda m: _contains(_norm(m), q))
        same = {a["repo"]: a["model"] for a in data.get("aliases", []) if _contains(_norm(a["repo"]), q)}
        tested = {*models, *same.values()}
        named = [slug for slug in families if tested & set(info.get(slug, {}).get("models", []))]
        models += sorted(same)
        if slugs or len(named) > 1:
            raise _ambiguous(query, [slug for slug in families if slug in (*slugs, *named)], models)
        if models:
            raise LookupFailure(
                f"{query!r} is only part of a model name, so there is no verdict to show. Pass one of these "
                f"Hugging Face repo IDs: {_list(models)}; or {named[0]} for the whole family"
            )
        slugs = [slug for slug in families if _contains(_norm(str(info.get(slug, {}).get("name", ""))), q)]
        if len(slugs) == 1:
            return slugs[0], "partial match", None
        if slugs:
            raise _ambiguous(query, slugs, [])
    quantized = _QUANT.search(repo.lower())
    raise _unknown(data, query, "a quantized or converted build (GGUF, AWQ, MLX, ...)" if quantized else None)


def find_alias(data: Mapping[str, Any], query: str) -> Mapping[str, Any] | None:
    """The ``aliases`` row for a repo ID (or its name without the organisation), if exactly one matches."""
    q = _norm(_listed(data, _repo_id(query)))
    rows: list[Mapping[str, Any]] = [
        a
        for a in data.get("aliases", [])
        if a["basis"] == "same_template" and q in {_norm(a["repo"]), _name(a["repo"])}
    ]
    return rows[0] if len(rows) == 1 else None


def _models(info: Mapping[str, Any], match: Any) -> list[str]:
    return sorted({str(m) for meta in info.values() for m in meta.get("models", []) if match(str(m))})


def _list(names: list[str]) -> str:
    more = len(names) - MAX_CANDIDATES
    return ", ".join(names[:MAX_CANDIDATES]) + (f" (and {more} more)" if more > 0 else "")


def _ambiguous(query: str, slugs: list[str], models: list[str]) -> LookupFailure:
    repos = f", or one of these Hugging Face repo IDs: {_list(models)}" if models else ""
    return LookupFailure(f"{query!r} matches several families ({', '.join(slugs)}); use a family slug{repos}")


def _originals(name: str, repos: Iterable[str]) -> list[str]:
    """Repos whose name starts ``name``, longest match first.

    A vendor word can be in front (``Meta-Llama-3.1-8B-Instruct``), and a separator can stand for the version dot.
    """

    def starts(own: str) -> bool:
        after = r"(?!\.?\d)" if own[-1:].isdigit() else ""
        return bool(own) and re.match("[a-z]*" + re.escape(own).replace(r"\.", "[ .]") + after, name) is not None

    return sorted((r for r in repos if starts(_name(r))), key=lambda r: -len(_name(r)))


def _relatives(name: str, models: Iterable[str]) -> list[str]:
    """Tested models with the same leading name and version as ``name``, else the same major version, nearest first.

    A tested name without a version, such as ``gpt-oss-20b``, needs the same leading name and size.
    """

    def lead(text: str, version: str) -> str:
        found = re.match(r"[a-z]+" + version, text)
        return found[0] if found else ""

    for version in (r"\d+(?:\.\d+)*", r"\d+"):
        q = lead(name, version)
        near = [m for m in models if q and (own := lead(_name(m), version)) and (q.endswith(own) or own.endswith(q))]
        if near:
            return sorted(near, key=lambda m: (-len(commonprefix([name, _name(m)])), m))
    unversioned = ((m, re.match(r"([a-z]+)(\d+b)", _name(m))) for m in models)
    return [m for m, own in unversioned if own and name.startswith(own[1]) and _contains(name, own[2])]


def _unknown(data: Mapping[str, Any], query: str, kind: str | None) -> LookupFailure:
    """Why a name has no answer, with the tested models nearest to it. Never picks one.

    ``kind`` names a runtime tag or quantized build, whose original repo is then worth looking up instead.
    """
    info: Mapping[str, Any] = data.get("family_info") or {}
    models = _models(info, lambda m: True)
    repos = sorted({*models, *(a["repo"] for a in data.get("aliases", []))})
    name = _norm(_QUANT.sub("", _repo_id(query).lower().replace(":", "-").rsplit("/", 1)[-1]))
    near = _originals(name, repos)
    if kind and not near and len(name) >= MIN_PARTIAL:  # a tag can shorten the name: gemma4:26b
        near = [r for r in repos if _contains(_name(r), name)]
    parts = [
        f"{query!r} looks like {kind}, not a Hugging Face repo ID. {_KEYED}."
        if kind
        else f"unknown family or model {query!r}; families: {', '.join(data['families'])}."
    ]
    if near:
        parts.append(
            f"Candidates only, not an answer: {_list(near)}. If one is the original of this model, look that up; "
            "a copy can have another chat template."
        )
    elif related := _relatives(name, models):
        parts.append(f"Not tested. Tested relatives, not a result for this model: {_list(related)}.")
    elif info:
        parts.append(f"Not covered: no tested model matches this name. To ask for it: {NEW_FAMILY}")
    else:
        parts.append("This matrix.json has no model list, so only family slugs and names were matched.")
    if len(name) < MIN_PARTIAL:
        parts.append(f"Partial matches need at least {MIN_PARTIAL} characters.")
    return LookupFailure(" ".join(parts))


def _as_shared(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """A tested model's evidence as seen from an untested repo with the same template: nothing is direct."""
    shared = {k: v + evidence["shared"].get(k, 0) for k, v in evidence["direct"].items()}
    direct = dict.fromkeys(shared, 0)
    return {**evidence, "basis": _evidence_basis(direct, shared), "direct": direct, "shared": shared}


def model_row(cell: Mapping[str, Any], model: str | None) -> Mapping[str, Any] | None:
    """A cell's result for one model, or None (no model named, no row, or unverified fixtures)."""
    if model is None or cell.get("fixtures_digest_matches") is False:
        return None
    row: Mapping[str, Any] | None = cell.get("models", {}).get(model)
    return row


def lookup(
    data: Mapping[str, Any],
    query: str,
    engine: str | None = None,
    base_url: str = DEFAULT_SITE,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Answer the question; every string in the result is made print-safe. Raises :class:`LookupFailure`.

    When the query named one model and a cell has per-model results for it, that cell reports the
    model's results (``scope`` "model"); otherwise the whole family's (``scope`` "family").
    A legacy per-model row may have only a family link (``page_scope`` "family").
    Missing evidence means the direct/shared split is unknown.
    Each row's ``freshness`` is judged at ``now`` (default: the current time).
    """
    family, how, model = resolve(data, query)
    same = find_alias(data, query) if how == SAME_TEMPLATE else None
    checked = now or datetime.now(timezone.utc)
    hours, freshness = engine_freshness(data, checked)
    engines = sorted({str(e["name"]) for e in data["engines"]})
    alias = None
    if engine is not None and engine.lower() not in {e.lower() for e in engines}:
        name = engine_name(engine)
        if name is None or name not in engines:
            f = next((v for k, v in freshness.items() if k.lower() == (name or engine).lower()), None)
            if f is not None:
                when = f["last_attempted_at"] or "an unknown time"
                raise LookupFailure(
                    clean(f"{engine!r} has no evidence in this matrix (latest attempt at {when}: {f['last_attempt']})")
                )
            raise LookupFailure(
                f"unknown engine {engine!r}; engines in this matrix: {', '.join(engines)}. There are no recorded "
                "results for any other app, but `canitoolcall probe` can test an OpenAI-compatible server."
            )
        alias, engine = {"query": clean(engine), "engine": name}, name
    cells = [
        c
        for c in data["cells"]
        if c["family"] == family and (engine is None or str(c["engine"]).lower() == engine.lower())
    ]
    if not cells:
        raise LookupFailure(f"the matrix has no cell for {family} on {engine or 'any engine'}")
    # One row per engine: its most recently run version.
    by_engine: dict[str, list[Mapping[str, Any]]] = {}
    for c in cells:
        by_engine.setdefault(str(c["engine"]), []).append(c)
    commits = {(str(e["name"]), str(e.get("version"))): e.get("commit") for e in data["engines"]}
    came_out = {(str(e["name"]), str(e.get("version"))): e.get("version_date") for e in data["engines"]}
    findings = {
        f["id"]: {"id": clean(f["id"]), "title": clean(f["title"]), "url": clean(urljoin(base_url, f["page"]))}
        for f in data.get("findings", [])
    }
    rows = []
    for name in sorted(by_engine):
        c = newest_cell(by_engine[name])
        verified = c.get("fixtures_digest_matches")
        r = model_row(c, model)
        page = r.get("page") if r else None
        evidence = r.get("evidence") if r else None
        if evidence is not None and same is not None:
            evidence = _as_shared(evidence)
        url = clean(urljoin(base_url, page or c["page"]))
        commit = commits.get((str(c["engine"]), str(c["engine_version"])))
        version_date = came_out.get((str(c["engine"]), str(c["engine_version"])))
        rows.append(
            {
                "engine": clean(c["engine"]),
                "engine_version": clean(c["engine_version"]),
                "version_date": None
                if version_date is None
                else {"kind": clean(version_date["kind"]), "date": clean(version_date["date"])},
                "scope": "family" if r is None else "model",
                "status": (r or c)["status"],
                "pass_rate": (r or c).get("pass_rate"),
                "counts": {clean(k): v for k, v in (r or c).get("counts", {}).items()},
                "disputed": _disputed(r or c),
                "run_at": clean(c["run_at"]),
                "unsupported_reasons": _unsupported(r or c),
                "fixtures_digest_matches": verified,
                "evidence": None
                if evidence is None
                else {
                    "basis": evidence["basis"],
                    "reference_models": [clean(ref) for ref in evidence["reference_models"]],
                    "direct": {clean(k): v for k, v in evidence["direct"].items()},
                    "shared": {clean(k): v for k, v in evidence["shared"].items()},
                },
                "failing_fixtures": None
                if "failing_fixtures" not in (r or {})
                else [clean(i) for i in (r or {})["failing_fixtures"]],
                "findings": None
                if "findings" not in (r or c)
                else [findings[i] for i in (r or c)["findings"] if i in findings],
                "page_scope": "model" if page else "family",
                "url": url,
                # Only public facts; a local or private matrix location never goes into the draft.
                "report_url": issue_url(
                    family=clean(family),
                    model=None if model is None else clean(model),
                    engine=clean(c["engine"]),
                    pin=clean(pin(c["engine_version"], None if commit is None else str(commit))),
                    run_date=_date(clean(c["run_at"])),
                    status=row_status_label(r or c),
                    scope=("family" if r is None else f"model, {evidence['basis']} evidence" if evidence else "model")
                    + (f"; asked for {clean(same['repo'])}, same template" if same is not None else ""),
                    page=url if url.startswith(DEFAULT_SITE) else None,
                ),
                # Judged by this row's own run: a newer version may not have replayed this family.
                "freshness": {
                    **freshness[clean(c["engine"])],
                    "status": freshness_status(c["run_at"], checked, hours),
                    "last_tested_at": clean(c["run_at"]),
                },
            }
        )
    result: dict[str, Any] = {
        "query": clean(query),
        "family": clean(family),
        "matched_by": how,
        "model": None if model is None else clean(model),
        "schema_version": clean(data["schema_version"]),
        "generated_at": None if data.get("generated_at") is None else clean(data["generated_at"]),
        "freshness_checked_at": _utc_iso(checked),
        "stale_after_hours": hours,
        "cells": rows,
        "unavailable_engines": {k: v for k, v in freshness.items() if v["status"] == "unavailable" and engine is None},
    }
    if alias is not None:
        result["engine_alias"] = alias
    if same is not None:
        result["alias"] = {k: clean(same[k]) for k in ALIAS_FIELDS}
    if note := _note(result):
        result["note"] = note
    return result


def _note(result: Mapping[str, Any]) -> str:
    """What the rows do not say about the name that was asked for; empty when they are about exactly that."""
    parts = []
    if result["matched_by"] == "partial match":
        parts.append(
            f"{result['query']!r} only partly matches a name, so these rows cover the whole {result['family']} "
            "family. They give no verdict on one model; pass its full Hugging Face repo ID for that."
        )
    if alias := result.get("alias"):
        parts.append(
            f"{alias['repo']} was not tested. At the pinned revisions its chat template and tokenizer are identical "
            f"to those of {alias['model']}, and every model row is a result for {alias['model']}. An engine that "
            "chooses its parser by model name can still choose another one."
        )
    if result["model"] is not None and any(c["scope"] == "family" for c in result["cells"]):
        parts.append("A family row covers the whole family. It gives no verdict for this model.")
    return clean(" ".join(parts))


def format_table(result: Mapping[str, Any]) -> str:
    """A short human table for :func:`lookup` output."""
    lines = [clean(f"{result['family']} (matched {result['query']!r} by {result['matched_by']})")]
    if result.get("note"):
        lines.append(clean(result["note"]))
    model = result.get("model")
    if model is not None:
        resolved = f" (resolved from {result['query']!r})" if model != result["query"] else ""
        lines.append(clean(f"Model query for {model}{resolved}"))
    alias = result.get("engine_alias")
    if alias is not None:
        lines.append(clean(f"Engine {alias['query']!r} resolved to {alias['engine']}"))
    rows = []
    for c in result["cells"]:
        basis = (c.get("evidence") or {}).get("basis", "unknown")
        disputed = c.get("disputed") or {}
        left_out = sum(disputed.get("counts", {}).values())
        counts = " ".join(f"{k}={v}" for k, v in [*c["counts"].items(), ("disputed", left_out)] if v)
        rows.append(
            (
                clean(f"{c['engine']} {c['engine_version']}"),
                clean((c.get("version_date") or {}).get("date", "unknown")),
                clean(_date(c["run_at"])),
                clean((c.get("freshness") or {}).get("status", "unknown")),
                "family" if c["scope"] == "family" else clean(basis),
                DISPUTED_LABEL if disputed.get("headline_withheld") else clean(c["status"]),
                _pct(c["pass_rate"]),
                clean(counts or "-"),
                clean(c["url"]),
            )
        )
    head = ("ENGINE", "VERSION DATE", "RUN DATE", "FRESHNESS", "EVIDENCE", "STATUS", "STRICT", "COUNTS", "PAGE")
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head) - 1)]
    for r in [head, *rows]:
        lines.append("  ".join(r[i].ljust(w) for i, w in enumerate(widths)) + "  " + r[-1])
    for c in result["cells"]:
        if failing := c.get("failing_fixtures"):
            shown = failing[:MAX_SHOWN_FAILING]
            more = c["counts"].get("fail", 0) - len(shown)
            rest = f" (and {more} more)" if more > 0 else ""
            lines.append(clean(f"Failing on {c['engine']}: {', '.join(shown)}{rest}"))
    for c in result["cells"]:
        lines.extend(clean(f"Known bug on {c['engine']}: {f['title']}. {f['url']}") for f in c.get("findings") or [])
    for c in result["cells"]:
        if d := c.get("disputed"):
            shown = " ".join(f"{k}={v}" for k, v in d["counts"].items() if v)
            verdict = " They would change the status, so there is none." if d["headline_withheld"] else ""
            lines.append(clean(f"Disputed on {c['engine']}, not counted: {shown}.{verdict}"))
            lines.extend(clean(f"  {x['count']} {x['id']}: {x['reason']} {x['url']}") for x in d["reasons"])
    gaps = [(c, x) for c in result["cells"] for x in c.get("unsupported_reasons") or []]
    if gaps:
        lines.append("Unsupported (code: recorded reason):")
    for c, x in gaps:
        reason = x["reason"] if x["reason"] is not None else "no reason in this matrix"
        lines.append(clean(f"  {c['engine']} {c['engine_version']}: {x['count']} {x['code']}: {reason}"))
    lines.extend(_freshness_notes(result))
    if model is not None:
        bases = {r[4] for r in rows}
        if any(c.get("fixtures_digest_matches") is False for c in result["cells"]):
            lines.append("Unverified fixtures prevent model attribution for the affected runs.")
        if "shared" in bases:
            lines.append("Shared rows have scored cases only from other reference models using the same format.")
        if "mixed" in bases:
            lines.append("Mixed rows combine direct cases with cases from other reference models.")
        if "unscored" in bases:
            lines.append("Unscored rows have no parser verdict that counts.")
        if "unknown" in bases:
            lines.append("Unknown evidence means the matrix does not distinguish direct from shared cases.")
        if any(c["scope"] == "model" and c.get("page_scope") == "family" for c in result["cells"]):
            lines.append("Model rows without a model page link to the family page.")
    return "\n".join(lines)


def _freshness_notes(result: Mapping[str, Any]) -> list[str]:
    """Say when evidence is old or the latest attempt did not refresh it."""
    hours = result.get("stale_after_hours", STALE_AFTER_HOURS)
    notes = []
    stale = [
        f"{c['engine']} {_date(c['freshness']['last_tested_at'])}"
        for c in result["cells"]
        if (c.get("freshness") or {}).get("status") == "stale"
    ]
    if stale:
        notes.append(
            f"Stale evidence, last tested more than {hours:g} hours before {_date(result['freshness_checked_at'])}: "
            f"{', '.join(stale)}. Check before citing."
        )
    for c in result["cells"]:
        f = c.get("freshness") or {}
        name = c["engine"]
        if f.get("last_attempt") in ("failed", "withheld"):
            notes.append(
                f"{name}: the latest attempt ({_date(f['last_attempted_at'] or '')}) was {f['last_attempt']}; "
                "these results are from the earlier run."
            )
    for name, f in result.get("unavailable_engines", {}).items():
        attempt = f["last_attempt"] or "unknown"
        notes.append(f"{name}: no evidence in this matrix (latest attempt: {attempt}).")
    return [clean(n) for n in notes]
