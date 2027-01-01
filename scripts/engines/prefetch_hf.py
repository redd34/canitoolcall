"""Warm the Hugging Face cache with every tokenizer/config/template file the fixtures pin.

Downloads, at the pinned revisions, the files adapters read (never weights) for
every ``family.json`` reference model, its declared mirror, every fixture
``tokenizer`` pin, and the transformers adapter's ``PINNED_REPOS`` (the revisions
it reads ``response_template`` from), the reviewed remote-code pins and the adapter tests' own
render pins. Afterwards replays can run with ``HF_HUB_OFFLINE=1`` (DESIGN.md adapter rule 10),
so bulk runs never hit Hub rate limits. Repository code
(``tokenization_*.py``, ``configuration_*.py`` and the sibling modules they import
relatively, as transformers loads them) is fetched only for the reviewed pins in
``canitoolcall.adapters.base.REMOTE_CODE_ALLOWLIST``. Set ``HF_TOKEN`` to raise
anonymous rate limits; it is optional because every pinned repo is public.

Run from the repo root::

    uv run --no-project --with huggingface-hub==1.33.0 python scripts/engines/prefetch_hf.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from canitoolcall.adapters import transformers as transformers_adapter  # noqa: E402  (stdlib-only import)
from canitoolcall.adapters.base import (  # noqa: E402
    REMOTE_CODE_ALLOWLIST,
    REMOTE_CODE_PATTERNS,
    missing_relative_imports,
    trusts_remote_code,
)

ALLOW = [
    "config.json",
    "generation_config.json",
    "params.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "vocab.json",
    "merges.txt",
    "tekken.json",
    "chat_template.jinja",
    "chat_template.json",
    "*.jinja",
    "encoding/*.py",
    "tokenizer-compat/*",  # Qwen4's conventional tokenizer and response template
]
ADAPTER_TEST_PINS = [
    # tests/adapters/test_sglang.py and test_vllm.py render a tool-call turn through these templates
    # at test time; no family.json reference model or fixture tokenizer pin names them
    # (Kimi-K2-Instruct is in REMOTE_CODE_ALLOWLIST).
    ("zai-org/GLM-4.5-Air", "a24ceef6ce4f3536971efe9b778bdaa1bab18daa"),
]
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def pins(root: Path = ROOT) -> dict[tuple[str, str], None]:
    out: dict[tuple[str, str], None] = {}
    for fam in sorted((root / "fixtures").glob("*/family.json")):
        for ref in json.loads(fam.read_text(encoding="utf-8"))["reference_models"]:
            out[(ref["repo"], ref["revision"])] = None
            if ref.get("mirror"):
                out[(ref["mirror"]["repo"], ref["mirror"]["revision"])] = None
    for jl in sorted((root / "fixtures").glob("*/*.jsonl")):
        for line in jl.read_text(encoding="utf-8").splitlines():
            tok = json.loads(line).get("tokenizer") if line.strip() else None
            if tok:
                out[(tok["repo"], tok["revision"])] = None
    out.update(dict.fromkeys(transformers_adapter.PINNED_REPOS.items()))
    out.update(dict.fromkeys(sorted(REMOTE_CODE_ALLOWLIST)))  # reviewed pins the adapter tests load too
    out.update(dict.fromkeys(ADAPTER_TEST_PINS))
    return out


def fetch(repo: str, revision: str, allow: list[str]) -> Path:
    """Download ``allow`` at ``revision``; for remote-code pins, also every module it imports."""
    from huggingface_hub import snapshot_download

    remote = trusts_remote_code(repo, revision)
    snap = Path(
        snapshot_download(
            repo, revision=revision, allow_patterns=allow + (list(REMOTE_CODE_PATTERNS) if remote else [])
        )
    )
    requested: set[str] = set()
    while remote and (todo := [f for f in missing_relative_imports(snap) if f not in requested]):
        requested.update(todo)  # a module missing from the repo is left to the loader to report
        snap = Path(snapshot_download(repo, revision=revision, allow_patterns=todo))
    return snap


def main() -> int:
    failed = 0
    for repo, revision in pins():
        if not HEX40.match(revision):
            print(f"skip {repo}@{revision}: not a full commit sha", file=sys.stderr)
            failed += 1
            continue
        if repo.startswith("meta-llama/"):
            continue  # gated; fixtures pin the documented ungated mirror instead
        try:
            fetch(repo, revision, ALLOW)
            print(f"cached {repo}@{revision[:12]}")
        except Exception as e:
            print(f"FAILED {repo}@{revision[:12]}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
