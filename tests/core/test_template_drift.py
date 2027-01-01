"""The template drift script must look at every fixture that pins a template."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_template_drift.py"


def test_every_pinned_template_is_checked_or_listed() -> None:
    spec = importlib.util.spec_from_file_location("check_template_drift", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pinned, other = module.sources()
    repos = {repo: path for repo, _, path in pinned}
    assert repos["deepseek-ai/DeepSeek-V4.1-Flash"] == "encoding/encoding.py"  # the encoder, not a Jinja file
    assert repos["mistralai/Ministral-3-14B-Instruct-2512"] == ""  # links the repo; main() picks the tokenizer file
    assert not [url for url in other if "huggingface.co" in url]
