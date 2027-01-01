"""Tests for the vLLM Rust frontend adapter.

The ``engine("vllm_rust")`` tests need ``.venvs/vllm_rust`` from
``scripts/engines/vllm_rust.sh`` and are skipped without it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from canitoolcall.adapters import vllm_rust
from canitoolcall.adapters.base import ReplayInput
from canitoolcall.adapters.vllm_rust import VllmRustAdapter, template_info
from canitoolcall.runner import RunConfig, run

ONE_CALL_PER_FAMILY = (
    "deepseek/vllm-v3-single-call",
    "gemma4/single-call",
    "glm/glm45-single-call",
    "gpt-oss/harmony-single-call",
    "kimi/k2i-vllm-single-call-content-before",
    "llama/l3-single-call",
    "minimax/single-call",
    "mistral/v13-single-call",
    "nemotron/v3-single-call",
    "qwen3-hermes/single-call-thinking",
    "qwen3-xml/q38-single-call",
    "seed-oss/single-call",
)


@pytest.mark.parametrize(
    ("family", "model", "supported"),
    [
        ("qwen3-hermes", "Qwen/Qwen3-8B", True),
        ("gpt-oss", "openai/gpt-oss-20b", True),
        ("mistral", "mistralai/Ministral-3-14B-Instruct-2512", True),
        ("mistral", "mistralai/Magistral-Small-2509", False),
        ("mistral", "mistralai/Mistral-Small-3.2-24B-Instruct-2506", False),
        ("mistral", "mistralai/Mistral-Small-3.1-24B-Instruct-2503", True),
        ("llama", "meta-llama/Llama-4-Scout-17B-16E-Instruct", False),
        ("no-such-family", "x/y", False),
    ],
)
def test_supports(family: str, model: str, supported: bool) -> None:
    support = VllmRustAdapter().supports(family, model)
    assert support.supported is supported
    assert supported or (support.reason and support.code)


def test_template_info_reads_what_the_server_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def info(renderer: str, *lines: str) -> dict[str, Any]:
        loaded = f'INFO loaded chat backend with Hugging Face model files model_id="x/y" renderer="{renderer}"'
        return template_info("\n".join([*lines, loaded]), "x/y", "abc")

    def sha256(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    assert info("harmony") == {"renderer": "harmony", "source": "built into vllm-rs (no Jinja template)"}

    jinja = tmp_path / "chat_template.jinja"
    jinja.write_text("dedicated\n", encoding="utf-8")
    dedicated = f"INFO loaded dedicated chat template file, overriding tokenizer_config chat_template path={jinja}"
    assert info("hf", dedicated) == {"renderer": "hf", "source": jinja.name, "sha256": sha256("dedicated\n")}

    config = tmp_path / "tokenizer_config.json"
    hub = SimpleNamespace(try_to_load_from_cache=lambda repo, name, revision: str(config))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    named = [{"name": "default", "template": "plain"}, {"name": "tool_use", "template": "tools"}]
    for chat_template, used in (("plain", "plain"), (named, "tools"), (named[:1], "plain")):
        config.write_text(json.dumps({"chat_template": chat_template}), encoding="utf-8")
        assert info("hf") == {"renderer": "hf", "source": config.name, "sha256": sha256(used)}

    config.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="x/y@abc have none"):
        info("hf")
    with pytest.raises(RuntimeError, match="did not log its renderer"):
        template_info("INFO something else", "x/y", "abc")


def test_special_ids_come_from_both_tokenizer_files(monkeypatch: pytest.MonkeyPatch) -> None:
    files: dict[str, Any] = {
        "tokenizer.json": {"added_tokens": [{"id": 1, "special": True}, {"id": 2, "special": False}]},
        "tokenizer_config.json": {"added_tokens_decoder": {"2": {"special": True}, "3": {"special": True}, "4": {}}},
    }
    monkeypatch.setattr(vllm_rust, "cached_json", lambda repo, revision, name: files[name])
    assert vllm_rust.special_ids("x/y", "both") == {1, 3}
    files["tokenizer.json"] = {}  # a repo with a tiktoken file
    assert vllm_rust.special_ids("x/y", "tiktoken") == {2, 3}


class FakeFrontend:
    def __init__(self, status: int = 200, reply: str = "") -> None:
        self.status, self.reply = status, reply

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, str]:
        return self.status, self.reply


@pytest.mark.parametrize(
    ("stop_tokens", "frontend", "error"),
    [
        ((), FakeFrontend(), "no stop token known for x/y"),
        (("<eos>",), FakeFrontend(400, "bad"), "cannot tokenize stop token '<eos>': HTTP 400: bad"),
        (("<eos>",), FakeFrontend(200, '{"tokens": [1, 2]}'), "stop token '<eos>' is not one token for x/y"),
    ],
)
def test_stop_token_errors_name_the_token(stop_tokens: tuple[str, ...], frontend: Any, error: str) -> None:
    raw = ReplayInput("f", "family", "x/y", "text", stop_tokens=stop_tokens)
    with pytest.raises((ValueError, RuntimeError), match=error):
        VllmRustAdapter._stop_token(raw, frontend)


def test_server_is_not_kept_when_its_template_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise later fixtures replay on it with another model's template record."""
    closed: list[str] = []

    class Server:
        def __init__(self, argv: list[str]) -> None:
            self.startup_log = argv[2]  # the model

        def close(self) -> None:
            closed.append(self.startup_log)

    def info(log: str, repo: str, revision: str) -> dict[str, Any]:
        if repo.endswith("bad"):
            raise RuntimeError("no template")
        return {"source": repo}

    monkeypatch.setattr(vllm_rust, "Frontend", Server)
    monkeypatch.setattr(vllm_rust, "template_info", info)
    monkeypatch.setattr(
        vllm_rust.importlib.metadata, "distribution", lambda name: SimpleNamespace(locate_file=lambda path: path)
    )
    adapter = VllmRustAdapter()
    monkeypatch.setattr(adapter, "_engine", SimpleNamespace(port=1))
    good, bad = (ReplayInput("f", "qwen3-hermes", f"Qwen/{m}", "text") for m in ("Qwen3-good", "Qwen3-bad"))

    _, first = adapter._serve(good)
    assert adapter._serve(good)[1] is first
    for _ in range(2):  # every fixture of the model reports the error, not only the first
        with pytest.raises(RuntimeError, match="no template"):
            adapter._serve(bad)
    assert adapter._serve(good)[1].startup_log == good.model
    assert adapter._template == {"source": good.model}
    assert closed == [good.model, bad.model, bad.model]


class FakeEngine:
    """Fails during the request, as :class:`ReplayEngine` does when its handler raises."""

    updates: list[list[int]]
    stop_token: int | None

    @property
    def error(self) -> Exception | None:
        return KeyError("boom")

    @error.setter
    def error(self, value: Exception | None) -> None: ...


@pytest.mark.parametrize("status", [200, 500])
def test_replay_engine_failure_is_a_harness_error(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    adapter = VllmRustAdapter()
    monkeypatch.setattr(adapter, "_serve", lambda raw: (FakeEngine(), FakeFrontend(status, "{}")))
    raw = ReplayInput("f", "family", "x/y", "text", token_ids=(1,), truncated=True)
    with pytest.raises(RuntimeError, match="the replay engine failed"):
        adapter.parse(raw, [])
    with pytest.raises(ValueError, match="nothing to replay"):
        adapter.parse_stream(raw, [], [])


@pytest.mark.engine("vllm_rust")
def test_engine_replays_one_call_per_family() -> None:
    cases = run(RunConfig(engine="vllm_rust", ids=ONE_CALL_PER_FAMILY)).cases
    assert len(cases) == len(ONE_CALL_PER_FAMILY)
    assert {c.fixture_id: c.status for c in cases if c.status not in ("pass", "soft_pass")} == {}
    assert {c.fixture_id: c.skipped_strategies for c in cases if c.skipped_strategies} == {}
