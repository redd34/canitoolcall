"""Copy the results files a published matrix was built from, unchanged.

    uv run python scripts/carry_forward.py --site https://redd34.github.io/canitoolcall/ --out previous-results
    uv run python scripts/carry_forward.py --site site/_build --out previous-results   # a local build

The nightly compares its reports with these files (scripts/validate_nightly.py
--previous). A failed night could also republish them. The script reads the
site's matrix.json (schema 1.4 or later lists each column's results file as
``engines[].data``), downloads exactly those files and checks that each one is
the run the matrix names: same engine, version and finish time. Anything
missing or different stops it, and then the nightly publishes nothing. The files are
never modified, so rebuilding from them cannot change when an engine was last
tested; only the attempt record passed to ``canitoolcall matrix --attempts`` is new.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urljoin

from canitoolcall.lookup import MAX_BYTES, TIMEOUT, LookupFailure, is_url, load_matrix
from canitoolcall.matrix import DATA_PATH
from canitoolcall.results import RunResults


def _read(site: str, rel: str) -> bytes:
    if is_url(site):
        base = site if site.endswith("/") else site + "/"
        req = urllib.request.Request(urljoin(base, rel), headers={"User-Agent": "canitoolcall-carry-forward"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw: bytes = resp.read(MAX_BYTES + 1)
    else:
        raw = (Path(site) / rel).read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{rel} is larger than {MAX_BYTES} bytes")
    return raw


def carry_forward(site: str, out: Path) -> list[str]:
    """Write the published results files to ``out``; return their names. Raises ValueError."""
    if is_url(site):
        source = urljoin(site if site.endswith("/") else site + "/", "matrix.json")
    else:
        source = str(Path(site) / "matrix.json")
    try:
        matrix = load_matrix(source)
    except LookupFailure as e:
        raise ValueError(str(e)) from e
    engines = matrix["engines"]
    if not engines:
        raise ValueError("the published matrix has no engine columns to carry forward")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    files: dict[str, bytes] = {}
    for entry in engines:
        rel = entry.get("data")
        label = f"{entry.get('name')} {entry.get('version')}"
        if not isinstance(rel, str) or not DATA_PATH.fullmatch(rel):
            raise ValueError(f"{label}: the published matrix does not name its results file (needs schema 1.4)")
        raw = _read(site, rel)
        try:
            run = RunResults.from_dict(json.loads(raw))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{rel}: not a results file: {e}") from e
        published = (entry.get("name"), entry.get("version"), entry.get("run_finished_at"))
        if (run.engine.name, run.engine.version, run.run.finished_at) != published:
            raise ValueError(f"{rel}: is not the run the published matrix lists for {label}")
        name = rel.removeprefix("data/")
        if name in files:
            raise ValueError(f"{rel}: listed twice")
        files[name] = raw
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        (out / name).write_bytes(raw)
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", required=True, help="published site URL, or a local site directory")
    parser.add_argument("--out", type=Path, required=True, help="empty directory for the results files")
    args = parser.parse_args(argv)
    try:
        names = carry_forward(args.site, args.out)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"Cannot carry the published results forward: {exc}", file=sys.stderr)
        return 1
    print(f"Carried forward {len(names)} published results files unchanged: {', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
