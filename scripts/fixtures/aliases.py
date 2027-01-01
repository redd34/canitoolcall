"""Find repos whose chat template and tokenizer are identical to a tested model's, and pin them.

    uv run python scripts/fixtures/aliases.py REPO ...   # look for these repos and add the ones that match
    uv run python scripts/fixtures/aliases.py            # recompute every row at its pinned revision

Writes ``fixtures/aliases.json``, which ``canitoolcall matrix`` copies into ``matrix.json`` and
``canitoolcall lookup`` answers from. Names are never compared. A repo matches a ``family.json``
reference model only when three sha256 values are equal:

* ``template_sha256``: the chat template (``chat_template.jinja``, else the one in ``tokenizer_config.json``);
* ``tokenizer_sha256``: ``tokenizer.json``;
* ``tokenizer_config_sha256``: the rest of ``tokenizer_config.json``, as sorted JSON.

The repo's current revision is tried first, then its older ones, because the fixtures pin the
reference model too. An older revision counts only if the two repos are also identical today. A repo
or reference model without these files is skipped: gated repos, GGUF files, and models whose template
is Python code or belongs to mistral-common.

Reads public Hugging Face metadata, templates and tokenizer files, never weights, and sends no token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "fixtures" / "aliases.json"
HUB = "https://huggingface.co"
Prints = tuple[str, str, str]


def get(path: str) -> bytes:
    request = urllib.request.Request(f"{HUB}/{path}", headers={"User-Agent": "canitoolcall-aliases"})
    for wait in (30, 120, 300, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            print(f"  rate limited, waiting {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(repo: str, revision: str) -> Prints | None:
    """The three hashes of a repo at a revision, or None without a Jinja template and both tokenizer files."""
    files = {f["path"]: f for f in json.loads(get(f"api/models/{repo}/tree/{revision}"))}
    if not {"tokenizer.json", "tokenizer_config.json"} <= files.keys():
        return None

    def read(name: str) -> bytes:
        return get(f"{repo}/resolve/{revision}/{name}")

    config = json.loads(read("tokenizer_config.json"))
    template = config.pop("chat_template", None)
    if "chat_template.jinja" in files:
        template = read("chat_template.jinja").decode("utf-8")
    if not isinstance(template, str):
        return None
    lfs = files["tokenizer.json"].get("lfs")  # the Hub stores large files under their sha256
    tokenizer = lfs["oid"] if lfs else sha256(read("tokenizer.json"))
    return sha256(template.encode("utf-8")), tokenizer, sha256(json.dumps(config, sort_keys=True).encode("utf-8"))


def references() -> dict[Prints, tuple[str, str]]:
    """Fingerprint -> (repo, revision) of the reference models at their fixture pins; the first one wins."""
    out: dict[Prints, tuple[str, str]] = {}
    for path in sorted((ROOT / "fixtures").glob("*/family.json")):
        for ref in json.loads(path.read_text(encoding="utf-8"))["reference_models"]:
            if ref.get("gated") or ref.get("tokenizer_mode") == "mistral":
                continue
            if (prints := fingerprint(ref["repo"], ref["revision"])) is not None:
                out.setdefault(prints, (ref["repo"], ref["revision"]))
    return out


def find(repo: str, known: dict[Prints, tuple[str, str]], revision: str | None = None) -> dict[str, Any] | None:
    """The table row for ``repo``: its newest revision (or only ``revision``) that equals a reference model."""
    try:
        revisions = [revision] if revision else [c["id"] for c in json.loads(get(f"api/models/{repo}/commits/main"))]
    except urllib.error.HTTPError as e:
        print(f"  {repo}: {e}", file=sys.stderr)  # gated, renamed or missing
        return None
    for rev in revisions:
        prints = fingerprint(repo, rev)
        if prints in known:
            model, model_revision = known[prints]
            if rev != revisions[0] and fingerprint(repo, revisions[0]) != fingerprint(model, "main"):
                return None
            return {
                "repo": repo,
                "revision": rev,
                "model": model,
                "model_revision": model_revision,
                "basis": "same_template",
                "template_sha256": prints[0],
                "tokenizer_sha256": prints[1],
                "tokenizer_config_sha256": prints[2],
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repos", nargs="*", metavar="REPO")
    args = parser.parse_args()
    old = {r["repo"]: r for r in json.loads(TABLE.read_text(encoding="utf-8"))["aliases"]} if TABLE.is_file() else {}
    known = references()
    rows, missing = dict(old), 0
    for repo in args.repos or old:
        row = find(repo, known, None if args.repos else old[repo]["revision"])
        if row is None:
            missing += 1
            rows.pop(repo, None)
            print(f"no match: {repo}")
        else:
            rows[repo] = row
            print(f"{repo}@{row['revision'][:10]} = {row['model']}@{row['model_revision'][:10]}")
    table = {"generator": "scripts/fixtures/aliases.py", "aliases": [rows[r] for r in sorted(rows, key=str.lower)]}
    TABLE.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return 1 if missing and not args.repos else 0


if __name__ == "__main__":
    raise SystemExit(main())
