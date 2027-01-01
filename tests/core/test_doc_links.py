"""Relative and blob/main links in the tracked docs resolve, anchors included.

The README of every release is frozen on PyPI and links here on ``main``, so
:data:`PUBLISHED` lists the targets that must keep existing even if no doc links to them.
"""

from __future__ import annotations

import re
import subprocess
from functools import cache
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
BLOB = re.compile(r"https://github\.com/redd34/canitoolcall/(?:blob|tree)/main/")
LINK = re.compile(r"\]\(<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\)|\bhref=\"([^\"]+)\"")
FENCE = re.compile(r"^ *(```|~~~).*?^ *\1[^\n]*$", re.MULTILINE | re.DOTALL)

PUBLISHED = """
AGENTS.md AGENTS.md#verify-an-upstream-fix-pr CHANGELOG.md CODE_OF_CONDUCT.md CONTRIBUTING.md LICENSE SECURITY.md
THIRD_PARTY_NOTICES.md WISHLIST.md WISHLIST.md#other-ways-to-help docs/DESIGN.md docs/ROADMAP.md docs/agent-clients.md
docs/coverage-facts.json docs/formats/README.md docs/formats/recovery.md docs/gemma4-streaming.md
docs/github-action.md docs/malformed-arguments.md docs/mcp-registry.md docs/probe.md docs/pytest-integration.md
docs/troubleshooting.md docs/upstream-reports.md results/2026-09-25/triage.jsonl docs/missing-call-after-reasoning.md
docs/probe-responses-api.md docs/probing-providers.md examples/README.md fixtures/ llms.txt
results/2026-09-25/README.md results/2026-11-15/README.md results/2026-11-15/triage.jsonl results/2026-12-17/README.md
results/2027-01-01/README.md
skills/canitoolcall-diagnose/SKILL.md spec/ spec/README.md spec/README.md#badges spec/README.md#matrixjson
spec/README.md#probe-summary-json spec/README.md#unsupported-reason-codes
"""


def tracked_docs() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md", "llms.txt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):  # an sdist has no git index
        return []
    return [p for p in out.splitlines() if not p.startswith(".claude/") and (ROOT / p).is_file()]


@cache
def anchors(path: Path) -> frozenset[str]:
    text = path.read_text(encoding="utf-8")
    found = set(re.findall(r"<a (?:id|name)=\"([^\"]+)\"", text))
    seen: dict[str, int] = {}
    for heading in re.findall(r"^#{1,6} +(.+?) *#*$", FENCE.sub("", text), re.MULTILINE):
        plain = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading).lower()
        slug = re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        found.add(f"{slug}-{n}" if n else slug)
    return frozenset(found)


def problem(source: Path, target: str) -> str | None:
    """Why ``target``, as linked from ``source``, does not resolve; None if it does or is external."""
    if BLOB.match(target):
        source, target = ROOT / "README.md", BLOB.sub("", target)
    if re.match(r"[a-z][a-z0-9+.-]*:", target):
        return None
    name, _, anchor = unquote(target).partition("#")
    path = (source.parent / name).resolve() if name else source
    if not path.exists():
        return f"{target}: no such file"
    if anchor and path.suffix == ".md" and anchor not in anchors(path):
        return f"{target}: no such heading"
    return None


@pytest.mark.parametrize("doc", tracked_docs())
def test_links_resolve(doc: str) -> None:
    source = ROOT / doc
    text = FENCE.sub("", source.read_text(encoding="utf-8"))
    links = {a or b for a, b in LINK.findall(text)}
    assert not [p for link in sorted(links) if (p := problem(source, link))]


@pytest.mark.parametrize("target", PUBLISHED.split())
def test_published_targets_still_exist(target: str) -> None:
    assert problem(ROOT / "README.md", target) is None


def test_retired_result_pages_redirect_to_a_doc() -> None:
    """The 0.4.0 README on PyPI links to this page, and the site drops a version's pages with its pin."""
    root = ROOT / "site" / "redirects"
    pages = [p.relative_to(root).as_posix() for p in root.rglob("*.html")]
    assert pages == ["cells/sglang/1.0.0/gemma4.html"]
    html = (root / pages[0]).read_text(encoding="utf-8")
    refresh = re.search(r'http-equiv="refresh" content="0; url=([^"]+)"', html)
    assert refresh and BLOB.match(refresh[1])
    assert problem(ROOT / "README.md", refresh[1]) is None
    # A page the build did make for that version wins over the redirect.
    nightly = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8")
    assert "cp -R --update=none site/redirects/. site/_build/" in nightly
