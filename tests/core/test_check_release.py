"""scripts/check_release.py refuses a release whose version, changelog and notes disagree."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest

from canitoolcall import __version__

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_release

sys.path.pop(0)

ROOT = Path(__file__).resolve().parents[2]

SERVER = "docs/mcp-registry/server.json"
NOTES = f"docs/release-notes/v{__version__}.md"
FILES = ("pyproject.toml", "action.yml", "CHANGELOG.md", "src/canitoolcall/__init__.py", SERVER, NOTES)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for name in FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


def _sub(path: Path, pattern: str, new: str, count: int = 1) -> None:
    text, n = re.subn(pattern, new, path.read_text(encoding="utf-8"), count=count, flags=re.MULTILINE)
    assert n
    path.write_text(text, encoding="utf-8")


def test_this_checkout_is_consistent(root: Path) -> None:
    assert check_release.problems(root) == check_release.problems() == []


@pytest.mark.parametrize(
    ("file", "pattern", "new", "message"),
    [
        ("action.yml", rf'default: "{re.escape(__version__)}"', 'default: "0.0.1"', "action.yml: "),
        (SERVER, r'^  "version": ".*"', '  "version": "0.0.1"', "server.json: version is 0.0.1"),
        (SERVER, r'^      "version": ".*"', '      "version": "0.0.1"', r"server.json: packages\[0\].version is 0.0.1"),
        (SERVER, r"\[mcp\]==[\d.]+", "[mcp]==0.0.1", r"server.json: the --with pin is canitoolcall\[mcp\]==0.0.1"),
        ("CHANGELOG.md", r"^## \[\d.*\n", "", "CHANGELOG.md: the newest dated heading"),
        (NOTES, r"^# .*", "# CanIToolCall v0.0.1", "the first line is not"),
        (NOTES, r"CHANGELOG\.md#\S+?\)", "CHANGELOG.md#001---2026-01-01)", "no link to CHANGELOG.md#"),
    ],
)
def test_each_mismatch_is_a_problem(root: Path, file: str, pattern: str, new: str, message: str) -> None:
    _sub(root / file, pattern, new)
    found = check_release.problems(root)
    assert any(re.search(message, p) for p in found), found


def test_missing_release_notes_are_a_problem(root: Path) -> None:
    (root / NOTES).unlink()
    assert check_release.problems(root) == [f"{NOTES} is missing"]


def test_a_bumped_version_alone_is_refused(root: Path) -> None:
    _sub(root / "src/canitoolcall/__init__.py", r'^__version__ = ".*"', '__version__ = "99.0.0"')
    assert len(check_release.problems(root)) == 6  # action, three in server.json, changelog, notes
