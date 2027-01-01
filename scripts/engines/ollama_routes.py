"""Write harnesses/ollama/routes.json: the route the pinned Ollama takes for each library model.

For each tag this reads the registry manifest, the config, the Go template and the GGUF
header (never weights), then asks Ollama's own selection code (harnesses/ollama/ctcroute).
Rerun it when the Ollama pin moves, or to pick up new library builds, and then rerun
scripts/engines/ollama.sh for their Go templates. It needs the clone that
scripts/engines/ollama.sh makes, Go, and network access:

    uv run python scripts/engines/ollama_routes.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import struct
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO, Any

ROOT = Path(__file__).resolve().parents[2]
CLONE = ROOT / ".engines" / "ollama" / "ollama"
TABLE = ROOT / "harnesses" / "ollama" / "routes.json"
REGISTRY = "https://registry.ollama.ai/v2/library"
MANIFEST_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
LAYER = "application/vnd.ollama.image."
HEADER_LIMIT = 64 << 20

TAGS: dict[str, str] = {
    "Qwen/Qwen3-0.6B": "qwen3:0.6b",
    "Qwen/Qwen3-8B": "qwen3:8b",
    "Qwen/Qwen3-32B": "qwen3:32b",
    "Qwen/Qwen3-30B-A3B": "qwen3:30b-a3b-q4_K_M",
    "Qwen/Qwen3-235B-A22B": "qwen3:235b-a22b-q4_K_M",
    "Qwen/Qwen3-4B-Instruct-2507": "qwen3:4b-instruct",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "qwen3:30b-instruct",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "qwen3:235b-instruct",
    "Qwen/Qwen3-4B-Thinking-2507": "qwen3:4b-thinking",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "qwen3:30b-thinking",
    "Qwen/Qwen3-235B-A22B-Thinking-2507": "qwen3:235b-thinking",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "qwen3-coder:30b",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": "qwen3-coder:480b",
    "Qwen/Qwen3-Coder-Next": "qwen3-coder-next:latest",
    "Qwen/Qwen3.5-9B": "qwen3.5:9b",
    "Qwen/Qwen3.6-35B-A3B": "qwen3.6:35b",
    "Qwen/Qwen3.8-27B": "qwen3.8:27b",
    "Qwen/Qwen4-35B-A3B": "qwen4:latest",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-v3.1:671b-q8_0",  # 671b and latest are the Terminus build
    "deepseek-ai/DeepSeek-V3.1-Terminus": "deepseek-v3.1:671b-terminus-q4_K_M",
    "deepseek-ai/DeepSeek-V4-Pro": "deepseek-v4-pro:cloud",
    "google/gemma-4-12B-it": "gemma4:12b",
    "google/gemma-4-26B-A4B-it": "gemma4:26b",
    "google/gemma-4-31B-it": "gemma4:31b",
    "meta-llama/Llama-3.1-8B-Instruct": "llama3.1:8b",
    "meta-llama/Llama-3.2-3B-Instruct": "llama3.2:3b",
    "meta-llama/Llama-3.3-70B-Instruct": "llama3.3:70b",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": "llama4:scout",
    "mistralai/Devstral-Small-2-24B-Instruct-2512": "devstral-small-2:24b",
    "mistralai/Magistral-Small-2506": "magistral:24b",
    "mistralai/Ministral-3-14B-Instruct-2512": "ministral-3:14b",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral:7b",
    "mistralai/Mistral-Medium-3.5-128B": "mistral-medium-3.5:128b",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "mistral-small3.2:24b",
    "moonshotai/Kimi-K2.6": "kimi-k2.6:cloud",
    "moonshotai/Kimi-K3": "kimi-k3:cloud",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "nemotron-3-nano:30b",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16": "nemotron-3-nano:4b",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "nemotron-3-super:120b",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "nemotron-3-ultra:cloud",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "nemotron-3.5-lightning:30b",
    "openai/gpt-oss-120b": "gpt-oss:120b",
    "openai/gpt-oss-20b": "gpt-oss:20b",
    "zai-org/GLM-4.7-Flash": "glm-4.7-flash:latest",
    "zai-org/GLM-5.3": "glm-5.3:cloud",
}
"""Hugging Face repo in the fixtures -> the library tag for that checkpoint (from ollama.com/library/<name>/tags).

Left out: repos with no tag, such as GLM-4.5, GLM-4.7 and DeepSeek-V3.2; repos whose library model is another or an
unstated checkpoint (Magistral-Small-2509, Devstral-Small-2507, DeepSeek-V3-0324); and DeepSeek-V4.1-Flash, whose local
tags are safetensors for the MLX runner.
"""

SELECTION = {
    "server/images.go": (
        "appendCapability",
        "chatTemplateCapabilities",
        "chatTemplateHasToolSupport",
        "chatTemplateHasToolRoundTrip",
        "chatTemplateHasToolCallIDs",
        "goTemplateCapabilities",
        "goTemplateHasToolRoundTrip",
        "hasMoreCapabilities",
        "sameCapabilities",
        "shouldPreferChatTemplate",
        "goTemplateEnvSet",
        "selectedTemplateSource",
    ),
    "server/routes.go": ("shouldUseHarmony", "parserNameForModel", "shouldUseGoTemplate"),
}
"""The functions of Ollama's package server that choose the route, by file."""


def extract(source: str, pattern: str) -> str:
    """The one match of ``pattern`` in gofmt-formatted source; anything else means the pin changed shape."""
    found = re.findall(pattern, source, re.MULTILINE | re.DOTALL)
    if len(found) != 1:
        raise SystemExit(f"{len(found)} matches for {pattern!r} in the pinned Ollama source; review the selection code")
    return str(found[0])


def selection_source(clone: Path) -> str:
    """selection.go: Ollama's selection functions, unchanged, plus the block that sets PreferChatTemplate."""
    parts = [
        "// Copied from the pinned Ollama source by scripts/engines/ollama_routes.py.\npackage main\n\nimport (\n"
        '\t"log/slog"\n\t"slices"\n\t"strings"\n\n\t"github.com/ollama/ollama/envconfig"\n'
        '\t"github.com/ollama/ollama/template"\n\t"github.com/ollama/ollama/thinking"\n'
        '\t"github.com/ollama/ollama/types/model"\n)\n'
    ]
    for path, names in SELECTION.items():
        source = (clone / path).read_text(encoding="utf-8")
        parts += [extract(source, rf"^func {name}\(.*?^}}\n") for name in names]
    images = (clone / "server/images.go").read_text(encoding="utf-8")
    block = extract(images, r"^\tggufCaps := .*?^\t}\n")
    parts.append(f"func preferChatTemplate(m *Model, ggufChatTemplate string) {{\n{block}}}\n")
    return "\n".join(parts)


def fetch(url: str, **headers: str) -> IO[bytes]:
    response: IO[bytes] = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    return response


def blob(name: str, digest: str) -> bytes:
    with fetch(f"{REGISTRY}/{name}/blobs/{digest}") as r:
        data = r.read()
    if f"sha256:{hashlib.sha256(data).hexdigest()}" != digest:
        raise SystemExit(f"{name}: blob does not match {digest}")
    return data


_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_metadata(stream: IO[bytes]) -> dict[str, Any]:
    """String and scalar metadata of a GGUF (v2 or later), read up to its tensor list."""

    def scalar(fmt: str) -> Any:
        return struct.unpack("<" + fmt, exactly(struct.calcsize("<" + fmt)))[0]

    def exactly(n: int) -> bytes:
        data = stream.read(n)
        if len(data) != n:
            raise SystemExit("GGUF header is larger than HEADER_LIMIT")
        return data

    def value(kind: int) -> Any:
        if kind == 8:
            return exactly(scalar("Q")).decode("utf-8", "replace")
        if kind == 9:
            item, count = scalar("I"), scalar("Q")
            if item in _SCALARS:
                exactly(count * struct.calcsize(_SCALARS[item]))
            else:
                for _ in range(count):
                    value(item)
            return None
        return scalar(_SCALARS[kind])

    if exactly(4) != b"GGUF" or scalar("I") < 2:
        raise SystemExit("not a GGUF v2+ file")
    scalar("Q")  # tensor count
    return {value(8): value(scalar("I")) for _ in range(scalar("Q"))}


def read_tag(model: str, tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The table row for a tag without its route, and the input for ctcroute."""
    name, _, ref = tag.partition(":")
    with fetch(f"{REGISTRY}/{name}/manifests/{ref}", Accept=MANIFEST_TYPE) as r:
        raw = r.read()
    manifest = json.loads(raw)
    if manifest["mediaType"] != MANIFEST_TYPE:
        raise SystemExit(f"{tag}: {manifest['mediaType']} is not handled")
    config = json.loads(blob(name, manifest["config"]["digest"]))
    layers: dict[str, str] = {}
    for layer in manifest["layers"]:
        layers.setdefault(layer["mediaType"], layer["digest"])
    template = layers.get(LAYER + "template") or layers.get(LAYER + "prompt")
    gguf: dict[str, Any] = {}
    if config.get("model_format") == "gguf":
        url = f"{REGISTRY}/{name}/blobs/{layers[LAYER + 'model']}"
        with fetch(url, Range=f"bytes=0-{HEADER_LIMIT - 1}") as r:
            gguf = gguf_metadata(r)
    chat = gguf.get("tokenizer.chat_template") or ""
    row = {
        "model": model,
        "tag": tag,
        "manifest": f"sha256:{hashlib.sha256(raw).hexdigest()}",
        "format": config.get("model_format") or None,
        "gguf_name": gguf.get("general.name"),
        "parser": config.get("parser"),
        "renderer": config.get("renderer"),
        "go_template": template,
        "gguf_chat_template_sha256": hashlib.sha256(chat.encode()).hexdigest() if chat else None,
    }
    go_template = blob(name, template).decode("utf-8") if template else None
    return row | {"remote": config.get("remote_model")}, {
        "config": config,
        "go_template": go_template,
        "chat_template": chat,
    }


def main() -> None:
    commit = subprocess.run(
        ["git", "-C", str(CLONE), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    command = CLONE / "cmd" / "ctcroute"
    command.mkdir(parents=True, exist_ok=True)
    (command / "main.go").write_text((ROOT / "harnesses/ollama/ctcroute/main.go").read_text())
    (command / "selection.go").write_text(selection_source(CLONE))
    rows, inputs = zip(*(read_tag(model, tag) for model, tag in sorted(TAGS.items())), strict=True)
    # Ollama reads OLLAMA_GO_TEMPLATE; the table is for the default.
    env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")} | {"CGO_ENABLED": "0"}
    replies = subprocess.run(
        ["go", "run", "./cmd/ctcroute"],
        cwd=CLONE, env=env, check=True, stdout=subprocess.PIPE, text=True,
        input="\n".join(map(json.dumps, inputs)),
    ).stdout.splitlines()  # fmt: skip
    for row, reply in zip(rows, replies, strict=True):
        # ChatHandler forwards a remote model before it selects anything.
        row["route"] = "cloud" if row.pop("remote") else json.loads(reply)["route"]
        print(f"{row['tag']:38} {row['route']:20} {row['parser'] or '-':20} {row['gguf_name'] or '-'}")
    table = {"ollama_commit": commit, "read_on": dt.date.today().isoformat(), "routes": rows}
    TABLE.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
