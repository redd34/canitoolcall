"""Refuse to release while versions disagree or something is not filled in.

Run from the repo root before tagging (the release workflow runs it too)::

    python scripts/check_release.py

Checks that the repository owner, the Code of Conduct contact and the security
policy are filled in, and that ``[project.urls]`` names the real repository.
Everything that names the release must match ``__version__``: the action.yml
default, docs/mcp-registry/server.json, the newest dated CHANGELOG.md heading, and
the release notes, which must link to that heading. The release workflow compares
the tag with the built package itself.
Exit code 0 when ready, 1 otherwise (each problem is printed).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - the release workflow runs 3.12
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]

PLACEHOLDERS = {
    "<owner>": ("README.md", "pyproject.toml", "CONTRIBUTING.md", "SECURITY.md"),
    "CONTACT METHOD": ("CODE_OF_CONDUCT.md",),
    "This is a stub": ("SECURITY.md",),
}


def problems(root: Path = ROOT) -> list[str]:
    out: list[str] = []
    for needle, files in PLACEHOLDERS.items():
        for name in files:
            path = root / name
            if not path.is_file():
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if needle in line:
                    out.append(f"{name}:{n}: placeholder {needle!r} is not filled in")
    if tomllib is not None:
        meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        urls = meta.get("project", {}).get("urls", {})
        for key in ("Homepage", "Issues"):
            if not urls.get(key):
                out.append(f"pyproject.toml: [project.urls] {key} is missing (set it to the real repository)")
    return out + version_problems(root)


def version_problems(root: Path) -> list[str]:
    """Each file that names another version than ``__version__``."""

    def search(name: str, pattern: str) -> re.Match[str] | None:
        return re.search(pattern, (root / name).read_text(encoding="utf-8"), re.MULTILINE)

    found = search("src/canitoolcall/__init__.py", r'^__version__ = "(.+)"$')
    if not found:
        return ["src/canitoolcall/__init__.py: no __version__"]
    version = found[1]
    out = []
    action = search("action.yml", r'^  version:\n(?:    .*\n)*?    default: "(.+)"$')
    if not action or action[1] != version:
        out.append(f"action.yml: the version default is {action and action[1]}, not {version}")
    name = "docs/mcp-registry/server.json"
    server = json.loads((root / name).read_text(encoding="utf-8"))
    (package,) = server["packages"]
    for label, value, expected in (
        ("version", server["version"], version),
        ("packages[0].version", package["version"], version),
        ("the --with pin", package["runtimeArguments"][0]["value"], f"canitoolcall[mcp]=={version}"),
    ):
        if value != expected:
            out.append(f"{name}: {label} is {value}, not {expected}")
    heading = search("CHANGELOG.md", r"^## \[(\d.*)\] - (\d{4}-\d{2}-\d{2})$")
    if not heading or heading[1] != version:
        out.append(f"CHANGELOG.md: the newest dated heading is for {heading and heading[1]}, not {version}")
    name = f"docs/release-notes/v{version}.md"
    if not (root / name).is_file():
        return [*out, f"{name} is missing"]
    title = f"# CanIToolCall v{version}"
    if not search(name, rf"\A{re.escape(title)}$"):
        out.append(f"{name}: the first line is not {title!r}")
    if heading and heading[1] == version:
        anchor = f"CHANGELOG.md#{version.replace('.', '')}---{heading[2]}"
        if not search(name, rf"{re.escape(anchor)}\b"):
            out.append(f"{name}: no link to {anchor}")
    return out


def main() -> int:
    found = problems()
    for p in found:
        print(p, file=sys.stderr)
    if found:
        print(f"{len(found)} release blocker(s); see docs/PUBLISHING.md", file=sys.stderr)
        return 1
    print("ready: no placeholders, and every version matches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
