"""Check our staged Registry contract without contacting PyPI or the Registry."""

from __future__ import annotations

import json
import re
from pathlib import Path

from canitoolcall.cli import build_parser

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/mcp-registry/server.json"


def test_registry_ownership_and_version() -> None:
    server = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert server["name"] == "io.github.redd34/canitoolcall"
    marker = f"<!-- mcp-name: {server['name']} -->"
    assert marker in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert server["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert server["repository"] == {"source": "github", "url": "https://github.com/redd34/canitoolcall"}
    assert 0 < len(server["description"]) <= 100
    assert re.fullmatch(r"\d+\.\d+\.\d+", server["version"])
    (package,) = server["packages"]
    assert package["version"] == server["version"]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == "canitoolcall"
    assert package["runtimeHint"] == "uvx"
    assert package["runtimeArguments"] == [
        {"type": "named", "name": "--with", "value": f"canitoolcall[mcp]=={server['version']}"}
    ]


def test_registry_starts_only_the_lookup_server() -> None:
    server = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert not server.get("remotes")
    (package,) = server["packages"]
    assert package["transport"] == {"type": "stdio"}
    assert not package.get("environmentVariables")
    assert package["packageArguments"] == [
        {"type": "positional", "value": "mcp"},
        {"type": "positional", "value": "--lookup-only"},
    ]
    args = build_parser().parse_args([arg["value"] for arg in package["packageArguments"]])
    assert args.command == "mcp" and args.lookup_only
    assert not args.allow_base_url and not args.allow_api_key_env
