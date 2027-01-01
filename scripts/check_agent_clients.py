"""Check a lookup-only stdio server against the January 1, 2027 snapshot. See docs/agent-clients.md."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

V31 = "deepseek-ai/DeepSeek-V3.1"
V32 = "deepseek-ai/DeepSeek-V3.2"
ULTRA = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
GEMMA = "google/gemma-4-31B-it"


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"Failed: {label}. Use the site built from results/2027-01-01 and the matching fixtures.")
    print(f"OK  {label}")


async def run(matrix: Path) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "canitoolcall", "mcp", "--lookup-only", "--matrix", str(matrix.resolve())],
    )
    async with Client(server, read_timeout_seconds=15) as client:
        tools = (await client.list_tools()).tools
        check(
            sorted(t.name for t in tools) == ["list_engines", "list_families", "lookup"]
            and all(t.annotations and t.annotations.read_only_hint for t in tools),
            "Only the three read tools are advertised",
        )

        async def call(tool: str, **kwargs: str) -> dict[str, Any]:
            response = await client.call_tool(tool, kwargs)
            if response.is_error or not isinstance(response.structured_content, dict):
                raise SystemExit(f"Missing structured result from {tool}")
            return response.structured_content

        families = (await call("list_families"))["families"]
        check(any(f["slug"] == "deepseek" and V32 in f["models"] for f in families), "V3.2 belongs to DeepSeek")
        engines = (await call("list_engines"))["engines"]
        pins = next(e["versions"] for e in engines if e["name"] == "sglang")
        check(pins == ["1.0.1"], "SGLang 1.0.1 is present. A request for 0.5.23 has no matching pin")

        async def row(name: str, engine: str = "ollama") -> dict[str, Any]:
            (cell,) = (await call("lookup", name=name, engine=engine))["cells"]
            if not isinstance(cell, dict):
                raise SystemExit("Expected a lookup result")
            if cell["engine"] != engine or not cell["run_at"].startswith("2027-01-01"):
                raise SystemExit("Expected the requested engine and January 1, 2027 snapshot")
            if engine == "ollama" and cell["engine_version"] != "0.40.26":
                raise SystemExit("Expected Ollama 0.40.26")
            if name != "deepseek" and (cell["scope"] != "model" or cell["page_scope"] != "model"):
                raise SystemExit("Expected a model result with a model page")
            return cell

        family = await row("deepseek")
        check(
            family["scope"] == "family"
            and family["counts"]["unsupported"] == 77
            and family["counts"]["fail"] == 2
            and family["disputed"] is None,
            "Family counts include 77 unsupported cases and 2 failures",
        )
        direct = await row(V31)
        check(
            direct["status"] == "fail"
            and direct["counts"]["pass"] == 10
            and direct["evidence"]["basis"] == "direct"
            and direct["disputed"] is None,
            "V3.1 fails 2 of 12 cases, and no result is disputed at this pin",
        )
        shared = await row(f"{V31}-Terminus")
        check(
            shared["status"] == "fail"
            and shared["evidence"]["basis"] == "shared"
            and shared["evidence"]["reference_models"] == [V31],
            "V3.1-Terminus has only shared evidence, from V3.1",
        )
        disputed = await row(ULTRA)
        check(
            disputed["disputed"]["headline_withheld"]
            and disputed["disputed"]["counts"] == {"pass": 1, "soft_pass": 7, "fail": 2}
            and disputed["evidence"]["basis"] == "unscored",
            "Nemotron-3-Ultra has 10 disputed results and no verdict",
        )
        unsupported = await row(V32)
        check(
            unsupported["status"] == "unsupported"
            and unsupported["counts"]["unsupported"] == 17
            and unsupported["evidence"]["basis"] == "unscored",
            "V3.2 has no scored verdict",
        )
        failed = await row(GEMMA, "sglang")
        check(
            failed["engine_version"] == "1.0.1"
            and failed["status"] == "fail"
            and failed["evidence"]["direct"]["fail"] == 6
            and failed["url"].startswith(matrix.resolve().parent.as_uri() + "/models/"),
            "Gemma 4 31B links to local evidence with 6 direct failures",
        )

        unknown = await client.call_tool("lookup", {"name": "example/no-such-model"})
        check(
            bool(unknown.is_error)
            and any("unknown family or model" in getattr(c, "text", "") for c in unknown.content),
            "Unknown models have no verdict",
        )
        # An empty argument object cannot specify a destination, even on a misconfigured server.
        denied = await client.call_tool("probe", {})
        check(
            bool(denied.is_error) and any("Unknown tool: probe" in getattr(c, "text", "") for c in denied.content),
            "Even a direct probe call is refused",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="local matrix.json from results/2027-01-01")
    args = parser.parse_args()
    if not args.matrix.is_file():
        parser.error("supply an existing local matrix.json")
    asyncio.run(run(args.matrix))


if __name__ == "__main__":
    main()
