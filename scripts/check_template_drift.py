"""List the fixture template files that changed on Hugging Face after our pin.

Each fixture's provenance links the file it was rendered from, at a pinned
revision. This compares that one file with the repo's main branch. Other files
the render used, such as Kimi-K3's tiktoken.model, are not checked. A change
does not mean a fixture is wrong: render both revisions and compare.

Run it by hand before a release. It reads public files only, never weights::

    uv run --no-project --with huggingface-hub==1.33.0 python scripts/check_template_drift.py

Exit 0 means no file changed, 1 means at least one did, or was not found at its pin.
Files outside Hugging Face, such as openai/harmony's encoding.rs, are listed as not checked
and do not change the exit code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_URL = re.compile(r"https://huggingface\.co/([^/]+/[^/]+)/(?:blob|tree)/([0-9a-f]{40})/?([^#?]*)")
# Mistral fixtures link the repo, not a file; the format is defined by one of these.
MISTRAL_TOKENIZERS = ["tekken.json", "tokenizer.model.v3"]


def sources(root: Path = ROOT) -> tuple[set[tuple[str, str, str]], set[str]]:
    """The (repo, revision, path) of every file a fixture was generated from, and the URLs that are not on the Hub."""
    pinned, other = set(), set()
    for jl in sorted((root / "fixtures").glob("*/*.jsonl")):
        for line in jl.read_text(encoding="utf-8").splitlines():
            provenance = json.loads(line)["provenance"] if line.strip() else {}
            if "template_sha256" not in provenance:
                continue
            match = HF_URL.match(provenance["source_url"])
            if match:
                pinned.add(match.groups())
            else:
                other.add(provenance["source_url"])
    return pinned, other


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download  # not a project dependency

    def chat_template(repo: str, revision: str) -> object:
        config = hf_hub_download(repo, "tokenizer_config.json", revision=revision)
        return json.loads(Path(config).read_text(encoding="utf-8")).get("chat_template")

    api, drift = HfApi(), 0
    pinned, other = sources()
    for repo, revision, path in sorted(pinned):
        paths = [path] if path else MISTRAL_TOKENIZERS
        old = {f.path: f for f in api.get_paths_info(repo, paths, revision=revision)}
        new = {f.path: f for f in api.get_paths_info(repo, paths, revision="main", expand=True)}
        if not old:
            print(f"not checked  {repo}: no {' or '.join(paths)} at {revision[:12]}")
            drift = 1
        for name, before in old.items():
            after = new.get(name)
            same = after is not None and after.blob_id == before.blob_id
            if not same and after is not None and name == "tokenizer_config.json":
                same = chat_template(repo, revision) == chat_template(repo, "main")
            if same:
                print(f"same         {repo}/{name}")
                continue
            drift = 1
            if after is None:
                print(f"GONE         {repo}/{name}: pinned {revision[:12]}")
                continue
            commit = f"{after.last_commit.oid[:12]} {after.last_commit.date:%Y-%m-%d} {after.last_commit.title}"
            print(f"CHANGED      {repo}/{name}: pinned {revision[:12]}, main {commit}")
    for url in sorted(other):
        print(f"not checked  {url}")
    return drift


if __name__ == "__main__":
    raise SystemExit(main())
