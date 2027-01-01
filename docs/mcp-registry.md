# MCP Registry entry

`io.github.redd34/canitoolcall` **0.4.0** has been in the [MCP Registry](https://registry.modelcontextprotocol.io/v0/servers?search=canitoolcall) since 2026-12-22. [server.json](mcp-registry/server.json) is the entry for 0.5.0, which is submitted once that version is on PyPI. It starts the lookup-only server, with `lookup`, `list_families` and `list_engines` and no `probe`.

To add the server to Claude Code, Codex or another client yourself, follow [the MCP page](agent-clients.md).

## What a client should run

A client that supports [Registry runtime and package arguments](https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json) should build this command:

```sh
uvx --with 'canitoolcall[mcp]==0.5.0' canitoolcall@0.5.0 mcp --lookup-only
```

Check the command your client resolved before you enable it. Without `--with`, the server stops and asks for the `mcp` extra. Without `--lookup-only`, it also offers `probe`, which can send requests to localhost. If the client drops either one, configure it by hand.

The Registry [checks the PyPI project](https://modelcontextprotocol.io/registry/package-types#pypi-packages) by its bare name, so `--with` installs the extra at the same version. For a new release, change the server version, the package version and the extra's pin together.

## Check a candidate locally

Run this from the release commit, before the [publishing steps](PUBLISHING.md). It downloads the official schema once. Then it checks the manifest, builds the wheel, runs the [eleven stdio checks](agent-clients.md#eleven-checks) on it and compares versions.

```sh
(
set -e
work=$(mktemp -d)
curl -fsS https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json -o "$work/schema.json"
uv build --build-constraints scripts/build-constraints.txt --out-dir "$work/dist"
uv venv "$work/venv"
wheel=$(find "$work/dist" -name '*.whl' -print -quit)
uv pip install --python "$work/venv/bin/python" "${wheel}[mcp]"
"$work/venv/bin/canitoolcall" matrix --results results/2027-01-01 --out "$work/site"
"$work/venv/bin/python" scripts/check_agent_clients.py --matrix "$work/site/matrix.json"
uv run pytest -q tests/core/test_mcp_registry.py tests/probe/test_mcp_server.py -k 'registry or lookup_only'
"$work/venv/bin/python" - "$work/schema.json" <<'PY'
import json
import sys
from importlib.metadata import distribution
from pathlib import Path
import jsonschema

server = json.loads(Path("docs/mcp-registry/server.json").read_text())
jsonschema.validate(server, json.loads(Path(sys.argv[1]).read_text()))
wheel = distribution("canitoolcall")
assert f"<!-- mcp-name: {server['name']} -->" in wheel.read_text("METADATA")
assert wheel.version == server["version"], "release wheel does not match staged Registry version"
PY
)
```

The last assertion fails if the checkout and `server.json` name different versions.

The Registry also needs the `mcp-name` marker from the README in the description of that version on PyPI (`https://pypi.org/pypi/canitoolcall/<version>/json`). So publish to PyPI first, look for the marker there, and repeat the client command with the released package. A local check cannot prove ownership or show how a particular client builds the command.
