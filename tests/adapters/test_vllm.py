"""Tests for the vLLM adapter.

* The fast tests need no engine: the parser map, ``supports``, the
  engine-free part of ``parser_config``, and stream accumulation.
* The ``@pytest.mark.engine("vllm")`` tests drive the real worker
  (``python -m canitoolcall.adapters.worker vllm``) in ``.venvs/vllm``. They
  are skipped when that venv is missing (see ``scripts/engines/vllm.sh``).

The engine tests replay the core sample, one corpus fixture per family (when
the corpus has one), and a tool-call turn per family rendered at test time
through the model's official chat template or encoder at a pinned revision.
Only families where the spike found that a history render equals the
generated format are rendered (see docs/formats/ and spec/README.md,
"History rendering is not generation").
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from canitoolcall.adapters import PYTHON_ENV, engine_python
from canitoolcall.adapters.base import ReplayInput, trusts_remote_code
from canitoolcall.adapters.vllm import (
    PARSERS,
    VllmAdapter,
    _StreamAccumulator,
    chat_template_kwargs_for,
    resolve_parsers,
)
from canitoolcall.chunking import DEFAULT_STRATEGIES
from canitoolcall.fixtures import (
    TokenizerPin,
    default_fixtures_dir,
    load_families,
    load_fixtures,
    read_jsonl,
    repo_root,
)

FAMILY_SLUGS = (
    "qwen3-hermes",
    "qwen3-xml",
    "gpt-oss",
    "deepseek",
    "kimi",
    "glm",
    "minimax",
    "llama",
    "mistral",
    "gemma4",
    "nemotron",
    "seed-oss",
    "qwen4",
)

# --------------------------------------------------------------------------- fast (no engine)


@pytest.mark.parametrize(
    ("family", "model", "tool", "reasoning"),
    [
        ("qwen3-hermes", "Qwen/Qwen3-0.6B", "hermes", "qwen3"),
        ("qwen3-hermes", "Qwen/Qwen3-8B", "hermes", "qwen3"),
        ("qwen3-hermes", "Qwen/Qwen3-4B-Instruct-2507", "hermes", None),
        ("qwen3-hermes", "Qwen/Qwen3-4B-Thinking-2507", "hermes", "deepseek_r1"),
        ("qwen3-hermes", "Qwen/Qwen2.5-7B-Instruct", "hermes", None),
        ("qwen3-xml", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_coder", None),
        ("qwen3-xml", "Qwen/Qwen3.5-9B", "qwen3_coder", "qwen3"),
        ("gpt-oss", "openai/gpt-oss-20b", "openai", "openai_gptoss"),
        ("deepseek", "deepseek-ai/DeepSeek-R1-0528", "deepseek_v3", "deepseek_r1"),
        ("deepseek", "deepseek-ai/DeepSeek-V3.1", "deepseek_v31", "deepseek_v3"),
        ("deepseek", "deepseek-ai/DeepSeek-V3.2", "deepseek_v32", "deepseek_v3"),
        ("deepseek", "deepseek-ai/DeepSeek-V4-Flash", "deepseek_v4", "deepseek_v4"),
        ("deepseek", "deepseek-ai/DeepSeek-V4.1-Flash", "deepseek_v41", "deepseek_v41"),
        ("kimi", "moonshotai/Kimi-K2-Instruct-0905", "kimi_k2", None),
        ("kimi", "moonshotai/Kimi-K2.6", "kimi_k2", "kimi_k2"),
        ("kimi", "moonshotai/Kimi-K3", "kimi_k3", "kimi_k3"),
        ("glm", "zai-org/GLM-4.5-Air", "glm45", "glm45"),
        ("glm", "zai-org/GLM-4.6", "glm45", "glm45"),
        ("glm", "zai-org/GLM-4.7", "glm47", "glm47"),
        ("glm", "zai-org/GLM-5.3", "glm47", "glm47"),
        ("minimax", "MiniMaxAI/MiniMax-M2.7", "minimax_m2", "minimax_m2"),
        ("minimax", "MiniMaxAI/MiniMax-M2", "minimax_m2", "minimax_m2"),
        ("minimax", "MiniMaxAI/MiniMax-M3", "minimax_m3", "minimax_m3"),
        ("minimax", "MiniMaxAI/MiniMax-M3.1-Flash", "minimax_m3", "minimax_m3"),
        ("llama", "meta-llama/Llama-3.1-8B-Instruct", "llama3_json", None),
        ("llama", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama4_pythonic", None),
        ("mistral", "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "mistral", None),
        ("mistral", "mistralai/Magistral-Small-2509", "mistral", "mistral"),
        ("mistral", "mistralai/Mistral-Medium-3.5-128B", "mistral", "mistral"),
        ("mistral", "mistralai/Ministral-3-14B-Reasoning-2512", "mistral", "mistral"),
        ("mistral", "mistralai/Ministral-3-14B-Instruct-2512", "mistral", None),
        ("mistral", "mistralai/Magistral-Small-2506", "mistral", "mistral"),
        ("mistral", "mistralai/Devstral-Small-2507", "mistral", None),
        ("gemma4", "google/gemma-4-31B-it", "gemma4", "gemma4"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "qwen3_coder", "nemotron_v3"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "qwen3_coder", "nemotron_v3"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "qwen3_coder", "nemotron_v3"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "qwen3_coder", "nemotron_v3"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "qwen3_coder", "nemotron_v3"),
        ("seed-oss", "ByteDance-Seed/Seed-OSS-36B-Instruct", "seed_oss", "seed_oss"),
        ("qwen4", "Qwen/Qwen4-35B-A3B", "qwen4", "qwen4"),
    ],
)
def test_parser_map(family: str, model: str, tool: str, reasoning: str | None) -> None:
    rule = resolve_parsers(family, model)
    assert rule is not None and rule.choice is not None
    assert (rule.choice.tool_parser, rule.choice.reasoning_parser) == (tool, reasoning)
    assert VllmAdapter().supports(family, model)


def test_parser_map_covers_known_families_only() -> None:
    assert set(PARSERS) <= set(FAMILY_SLUGS)


@pytest.mark.parametrize(
    ("family", "model"),
    [
        ("no-such-family", "Qwen/Qwen3-0.6B"),
        ("llama", "meta-llama/Llama-2-7b-chat-hf"),
        ("gemma4", "google/gemma-3-27b-it"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"),
        # Unverified Nemotron 3/3.5 repos: the rules name only the five checked templates.
        ("nemotron", "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16"),
        ("nemotron", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-GenRM"),
        # The repo name is anchored at its start too (start of the id or after the org).
        ("nemotron", "evil/XNVIDIA-Nemotron-3-Nano-4B-BF16"),
        ("minimax", "MiniMaxAI/MiniMax-M20"),
        ("minimax", "MiniMaxAI/MiniMax-M30"),
        ("minimax", "MiniMaxAI/MiniMax-M1-80k"),
    ],
)
def test_unsupported_is_honest(family: str, model: str) -> None:
    sup = VllmAdapter().supports(family, model)
    assert not sup
    assert sup.reason and f"vLLM {VllmAdapter.pinned_version}" in sup.reason


def test_module_does_not_import_vllm() -> None:
    code = "import sys, canitoolcall.adapters.vllm as m; m.VllmAdapter(); assert 'vllm' not in sys.modules"
    root = repo_root()
    assert root is not None
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=60)


def test_chat_template_kwargs() -> None:
    assert chat_template_kwargs_for(None) == {}
    assert chat_template_kwargs_for(False) == {"enable_thinking": False, "thinking": False}


def test_static_parser_config() -> None:
    raw = ReplayInput(
        fixture_id="deepseek/x",
        family="deepseek",
        model="deepseek-ai/DeepSeek-V3.1",
        text="",
        token_ids=(1, 2),
        tokenizer=TokenizerPin("deepseek-ai/DeepSeek-V3.1", "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db"),
        thinking=True,
    )
    cfg = VllmAdapter().static_parser_config(raw)
    assert cfg["tool_parser"] == "deepseek_v31" and cfg["reasoning_parser"] == "deepseek_v3"
    assert cfg["tokenizer"] == {
        "repo": "deepseek-ai/DeepSeek-V3.1",
        "revision": "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
        "requested_mode": "auto",
    }
    assert cfg["chat_template_kwargs"] == {"enable_thinking": True, "thinking": True}
    assert cfg["units_source"] == "fixture.output_token_ids"
    assert cfg["stop_token_in_final_delta"] is False
    json.dumps(cfg)  # recorded in results: must be JSON-serializable


def test_parser_config_without_engine() -> None:
    import importlib.util

    if importlib.util.find_spec("vllm") is not None:
        pytest.skip("vllm is importable here; the engine tests cover the resolved config")
    raw = ReplayInput(
        fixture_id="mistral/x",
        family="mistral",
        model="mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        text="",
        tokenizer_mode="mistral",
    )
    cfg = VllmAdapter().parser_config(raw)
    assert cfg["resolved"] is None
    assert cfg["tool_parser"] == "mistral" and cfg["reasoning_parser"] is None
    assert cfg["tokenizer"]["requested_mode"] == "mistral" and cfg["tokenizer"]["revision"] is None
    assert cfg["units_source"] == "engine tokenizer encode"


class _FakeParser:
    """Records what the adapter does with vLLM's composed ``Parser`` class."""

    reasoning_parser_cls: Any = None
    tool_parser_cls: Any = None
    always_adjust_request = False
    calls: list[tuple[str, Any]]

    def __init__(self, tokenizer: Any, tools: Any, **kwargs: Any) -> None:
        self.calls = type(self).calls
        self.calls.append(("init", sorted(kwargs)))

    def set_prompt_token_ids(self, ids: Any) -> None:
        self.calls.append(("set_prompt_token_ids", list(ids)))

    def adjust_request(self, request: Any) -> Any:
        self.calls.append(("adjust_request", None))
        return request

    def parse(self, text: str, request: Any, **kwargs: Any) -> Any:
        self.calls.append(("parse", text))
        return None, None, [SimpleNamespace(name="f", arguments="{}")]


def _fake_setup(parser_cls: Any, *, tools: list[Any] | None = None) -> Any:
    model = SimpleNamespace(repo="org/model", tok=SimpleNamespace(), model_type=None)
    return SimpleNamespace(
        model=model,
        parser_cls=parser_cls,
        is_harmony=False,
        tools=tools or [],
        chat_template_kwargs={},
        prompt_ids=[7, 8, 9],
    )


class _FakeChatRequest:
    """``ChatCompletionRequest``: the fields and the 0.36 method signature the adapter uses."""

    tools = None
    tool_choice = "none"
    add_special_tokens = False

    def build_chat_params(self) -> Any:
        return SimpleNamespace(chat_template_kwargs={}, get_apply_chat_template_kwargs=dict)


class _FakeBaseRenderer:
    """``BaseRenderer.resolve_chat_params`` with its 0.36 signature."""

    def resolve_chat_params(
        self,
        chat_params: Any,
        *,
        template_config: Any = None,
        template_kwargs: dict[str, Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        assert template_config is not None  # upstream reads self.chat_template_config without one
        return chat_params


class _FakeChatTemplateConfig:
    """``ChatTemplateConfig``: every argument has a default."""


REQUEST_MODULES: dict[str, Any] = {
    "vllm.entrypoints.openai.chat_completion.protocol": SimpleNamespace(
        ChatCompletionRequest=lambda **kw: _FakeChatRequest()
    ),
    "vllm.renderers.base": SimpleNamespace(BaseRenderer=_FakeBaseRenderer),
    "vllm.renderers.types": SimpleNamespace(ChatTemplateConfig=_FakeChatTemplateConfig),
}


def _fake_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the vLLM modules ``_request_and_parser`` imports (no engine needed)."""
    import canitoolcall.adapters.vllm as vllm_adapter

    modules = {
        **REQUEST_MODULES,
        "vllm.utils.mistral": SimpleNamespace(
            is_mistral_tool_parser=lambda cls: False, is_mistral_tokenizer=lambda tok: False
        ),
    }
    monkeypatch.setattr(vllm_adapter, "_imp", modules.__getitem__)


def test_adjust_request_gets_prompt_ids_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.34+ OnlineRenderer.preprocess_chat: set_prompt_token_ids(prompt) before adjust_request."""
    _fake_engine(monkeypatch)
    cls = type("P", (_FakeParser,), {"calls": [], "reasoning_parser_cls": object})
    VllmAdapter()._request_and_parser(_fake_setup(cls), stream=False)
    names = [c[0] for c in cls.calls]
    assert names.index("set_prompt_token_ids") < names.index("adjust_request")
    assert ("set_prompt_token_ids", [7, 8, 9]) in cls.calls


def test_always_adjust_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """``Parser.always_adjust_request`` (new in 0.34) forces adjust_request even with tool_choice none."""
    _fake_engine(monkeypatch)
    plain = type("P", (_FakeParser,), {"calls": []})
    VllmAdapter()._request_and_parser(_fake_setup(plain), stream=False)
    assert ("adjust_request", None) not in plain.calls
    always = type("A", (_FakeParser,), {"calls": [], "always_adjust_request": True})
    VllmAdapter()._request_and_parser(_fake_setup(always), stream=False)
    assert ("adjust_request", None) in always.calls


def test_nonstream_parse_gets_prompt_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.34+ chat_completion_full_generator: parser.set_prompt_token_ids(prompt) before parse."""
    cls = type("P", (_FakeParser,), {"calls": []})
    setup = _fake_setup(cls)
    adapter = VllmAdapter()
    monkeypatch.setattr(adapter, "_setup", lambda raw, tools: setup)
    monkeypatch.setattr(adapter, "_request_and_parser", lambda s, stream: (None, cls(None, None)))
    monkeypatch.setattr(adapter, "_detokenize", lambda s, r, groups: ["text"])
    raw = ReplayInput(fixture_id="x/y", family="qwen3-hermes", model="Qwen/Qwen3-0.6B", text="", token_ids=(1,))
    res = adapter.parse(raw, [])
    assert res.exception is None and [c.name for c in res.tool_calls] == ["f"]
    assert [c[0] for c in cls.calls][-2:] == ["set_prompt_token_ids", "parse"]
    assert cls.calls[-2] == ("set_prompt_token_ids", [7, 8, 9])


def test_get_parser_validates_against_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.34+ OpenAIServingChat passes ``tokenizer=`` to ParserManager.get_parser (startup check)."""
    import canitoolcall.adapters.vllm as vllm_adapter

    seen: dict[str, Any] = {}

    def get_parser(**kw: Any) -> Any:
        seen.update(kw)
        return _FakeParser

    tok = SimpleNamespace(decode=lambda ids, skip_special_tokens: "")
    model = SimpleNamespace(repo="Qwen/Qwen3-0.6B", tok=tok, model_type="qwen3", revision=None, requested_mode="hf")
    monkeypatch.setattr(
        vllm_adapter, "_imp", lambda name: SimpleNamespace(ParserManager=SimpleNamespace(get_parser=get_parser))
    )
    adapter = VllmAdapter()
    monkeypatch.setattr(adapter, "_model", lambda raw: model)
    monkeypatch.setattr(adapter, "_template_info", lambda m: {})
    monkeypatch.setattr(adapter, "_render_prompt", lambda s: [1])
    raw = ReplayInput(fixture_id="x/y", family="qwen3-hermes", model="Qwen/Qwen3-0.6B", text="")
    adapter._setup(raw, [])
    assert seen["tokenizer"] is tok
    assert seen["tool_parser_name"] == "hermes" and seen["reasoning_parser_name"] == "qwen3"


def test_engine_details_records_oss_harmony(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.34+ depends on ``oss-harmony`` (vllm#55128), which provides the ``openai_harmony`` module."""
    import canitoolcall.adapters.vllm as vllm_adapter

    monkeypatch.setattr(vllm_adapter, "_dist_version", lambda dist: f"v-{dist}")
    monkeypatch.setattr(vllm_adapter, "_imp", lambda name: (_ for _ in ()).throw(ImportError(name)))
    details = VllmAdapter().engine_details()
    assert details["oss-harmony"] == "v-oss-harmony"
    assert "openai-harmony" not in details


def test_kimi_k3_prompt_gets_text_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.36 KimiK3Renderer.render_messages: order, parse into text parts, prepare, then encode."""
    import canitoolcall.adapters.vllm as vllm_adapter

    seen: dict[str, Any] = {}
    tool_attrs: dict[int, tuple[str, int]] = {}

    def order(messages: list[Any]) -> tuple[list[Any], dict[int, tuple[str, int]]]:
        return messages, tool_attrs

    def prepare(messages: list[Any], conversation: list[Any], tool_attrs: dict[int, tuple[str, int]]) -> None:
        seen["prepared"] = (messages, conversation, tool_attrs)

    class Renderer:
        def _apply_chat_template(self, conversation: list[Any], params: Any) -> list[int]:
            seen["conversation"] = conversation
            return [5, 6]

    modules = {
        **REQUEST_MODULES,
        "vllm.renderers.kimi_k3": SimpleNamespace(
            _K3_THINKING_EFFORTS=("low", "high", "max"),
            _K31_THINKING_EFFORTS=("low", "medium", "high", "max"),
            _order_k3_tool_messages=order,
            _prepare_k3_conversation=prepare,
            KimiK3Renderer=Renderer,
        ),
    }
    monkeypatch.setattr(vllm_adapter, "_imp", modules.__getitem__)
    setup = _fake_setup(_FakeParser)
    setup.renderer = "kimi_k3"
    assert VllmAdapter()._render_prompt(setup) == [5, 6]
    text = vllm_adapter.PLACEHOLDER_USER_MESSAGE
    assert seen["conversation"] == [{"role": "user", "content": [{"type": "text", "text": text}]}]
    messages, conversation, attrs = seen["prepared"]
    assert messages == [{"role": "user", "content": text}]
    assert conversation is seen["conversation"] and attrs is tool_attrs


def test_harmony_prompt_stand_in_has_what_the_renderer_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.36 OnlineRenderer._make_request_with_harmony reads these attributes of ``self``."""
    import canitoolcall.adapters.vllm as vllm_adapter

    class OnlineRenderer:
        def _make_request_with_harmony(
            self: Any, request: Any, should_include_tools: bool = True, tok_params: Any = None
        ) -> tuple[list[Any], list[Any]]:
            assert self.renderer is None and self.enable_prompt_token_ids is False
            assert not self.supports_browsing and not self.supports_code_interpreter
            assert isinstance(self.chat_template_config, _FakeChatTemplateConfig)
            assert should_include_tools is False
            return [], [{"prompt_token_ids": [5, 6]}]

    modules = {**REQUEST_MODULES, "vllm.renderers.online_renderer": SimpleNamespace(OnlineRenderer=OnlineRenderer)}
    monkeypatch.setattr(vllm_adapter, "_imp", modules.__getitem__)
    setup = _fake_setup(_FakeParser)
    setup.renderer, setup.is_harmony = "hf", True
    assert VllmAdapter()._render_prompt(setup) == [5, 6]


def _delta(content: str | None = None, reasoning: str | None = None, calls: list[Any] | None = None) -> Any:
    return SimpleNamespace(content=content, reasoning=reasoning, tool_calls=calls or [])


def _call(index: int, name: str | None = None, arguments: str | None = None) -> Any:
    return SimpleNamespace(index=index, function=SimpleNamespace(name=name, arguments=arguments))


def test_stream_accumulator_openai_style() -> None:
    acc = _StreamAccumulator()
    acc.add(None)
    acc.add(_delta(reasoning="thin"))
    acc.add(_delta(reasoning="king", content=""))
    acc.add(_delta(calls=[_call(0, "get_weather", '{"city": '), _call(1, "search")]))
    acc.add(_delta(calls=[_call(0, None, '"Paris"}'), _call(1, None, "{}")]))
    acc.add(_delta(content="done"))
    res = acc.result()
    assert res.reasoning_content == "thinking" and res.content == "done"
    assert [(c.name, c.arguments_raw) for c in res.tool_calls] == [
        ("get_weather", '{"city": "Paris"}'),
        ("search", "{}"),
    ]
    # A repeated name is concatenated, as openai-python's accumulate_delta does.
    acc.add(_delta(calls=[_call(1, "search")]))
    assert acc.result(exception="X: y").tool_calls[1].name == "searchsearch"
    assert acc.result(exception="X: y").exception == "X: y"


def test_empty_stream_accumulator() -> None:
    res = _StreamAccumulator().result()
    assert res.content is None and res.reasoning_content is None and res.tool_calls == ()


# --------------------------------------------------------------------------- engine (real worker)

STRATEGIES = [s.id for s in DEFAULT_STRATEGIES]


def _vllm_python() -> Path:
    root = repo_root()
    py = engine_python("vllm", root)
    if not os.environ.get(PYTHON_ENV.format(ENGINE="VLLM")) and py == Path(sys.executable):
        pytest.skip("vllm env not set up (run scripts/engines/vllm.sh)")
    return py


def _hf_cached(repo: str, revision: str | None) -> bool:
    """Whether ``repo@revision`` has tokenizer files in the local HF cache (config/tokenizer only)."""
    if revision is None:
        return False
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshot = Path(os.environ.get("HF_HUB_CACHE", home / "hub")) / f"models--{repo.replace('/', '--')}"
    snapshot = snapshot / "snapshots" / revision
    return any((snapshot / name).is_file() for name in ("tokenizer_config.json", "tekken.json"))


def _engine_env(pins: Iterable[tuple[str, str | None]]) -> dict[str, str]:
    """Env for engine subprocesses: offline when every pinned tokenizer is cached (DESIGN.md rule 10)."""
    root = repo_root()
    assert root is not None
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    if all(_hf_cached(repo, rev) for repo, rev in pins):
        env["HF_HUB_OFFLINE"] = "1"
    return env


class Worker:
    """Minimal JSON-lines client for the adapter worker (protocol v1)."""

    def __init__(self, python: Path, env: dict[str, str]) -> None:
        self.proc = subprocess.Popen(
            [str(python), "-m", "canitoolcall.adapters.worker", "vllm"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )

    def call(self, msg: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, "worker exited"
        reply: dict[str, Any] = json.loads(line)
        return reply

    def replay(self, record: dict[str, Any], family: dict[str, Any] | None) -> dict[str, Any]:
        reply = self.call({"op": "replay", "fixture": record, "family": family, "strategies": STRATEGIES})
        assert reply["ok"], reply.get("error")
        return reply

    def close(self) -> None:
        try:
            self.call({"op": "shutdown"})
        finally:
            self.proc.wait(timeout=60)


SAMPLE_PIN = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")


@pytest.fixture(scope="module")
def worker() -> Iterator[Worker]:
    pins = [SAMPLE_PIN, *((c["repo"], c["revision"]) for c in RENDER_CASES)]
    w = Worker(_vllm_python(), _engine_env(pins))
    yield w
    w.close()


def _calls(result: dict[str, Any]) -> list[tuple[str, Any]]:
    return [(c["name"], json.loads(c["arguments_raw"])) for c in result["tool_calls"]]


def _check_replay_shape(reply: dict[str, Any], family: str, model: str) -> None:
    """Harness-level invariants (the engine's parse itself may legitimately be wrong)."""
    assert reply["supported"], reply.get("reason")
    rule = resolve_parsers(family, model)
    assert rule is not None and rule.choice is not None
    cfg = reply["parser_config"]
    assert (cfg["tool_parser"], cfg["reasoning_parser"]) == (rule.choice.tool_parser, rule.choice.reasoning_parser)
    assert cfg["tokenizer"]["resolved_revision"]
    assert cfg["template"]["source"]
    assert set(reply["streams"]) | set(reply.get("skipped", {})) == set(STRATEGIES)
    assert "special" in reply["streams"], reply.get("skipped")
    for res in [reply["nonstream"], *reply["streams"].values()]:
        assert set(res) == {"content", "reasoning_content", "tool_calls", "exception"}


@pytest.mark.engine("vllm")
def test_hello(worker: Worker) -> None:
    hello = worker.call({"op": "hello"})
    assert hello["ok"] and hello["engine"] == "vllm"
    assert hello["version"] == VllmAdapter.pinned_version
    assert hello["details"]["transformers"]


@pytest.mark.engine("vllm")
def test_parser_names_registered_in_engine() -> None:
    """Every name in PARSERS is registered in the installed vLLM."""
    root = repo_root()
    assert root is not None
    code = (
        "import json\n"
        "from vllm.tool_parsers import ToolParserManager as T\n"
        "from vllm.reasoning import ReasoningParserManager as R\n"
        "print(json.dumps([sorted(T.list_registered()), sorted(R.list_registered())]))\n"
    )
    out = subprocess.run(
        [str(_vllm_python()), "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    ).stdout
    tools, reasonings = json.loads(out.strip().splitlines()[-1])
    for rules in PARSERS.values():
        for rule in rules:
            assert rule.choice is not None
            assert rule.choice.tool_parser in tools, rule
            assert rule.choice.reasoning_parser is None or rule.choice.reasoning_parser in reasonings, rule


@pytest.mark.engine("vllm")
def test_core_sample(worker: Worker, sample_fixtures_dir: Path) -> None:
    ((_, rec),) = list(read_jsonl(sample_fixtures_dir / "qwen3-hermes" / "sample.jsonl"))
    fam = load_families(sample_fixtures_dir)["qwen3-hermes"].to_dict()
    reply = worker.replay(rec, fam)
    _check_replay_shape(reply, "qwen3-hermes", rec["models"][0])
    expected = [(c["name"], c["arguments"]) for c in rec["expected"]["tool_calls"]]
    assert _calls(reply["nonstream"]) == expected
    for sid, res in reply["streams"].items():
        assert _calls(res) == expected, sid
    cfg = reply["parser_config"]
    assert cfg["tokenizer"]["revision"] == rec["tokenizer"]["revision"]
    assert cfg["generation_prompt_match"] is True
    assert cfg["template"]["sha256"] == rec["provenance"]["template_sha256"]


@pytest.mark.engine("vllm")
@pytest.mark.parametrize("family", FAMILY_SLUGS)
def test_corpus_fixture_per_family(family: str) -> None:
    """Replay the first supported corpus fixture of each family through the real worker."""
    root = default_fixtures_dir()
    if not (root / family / "family.json").is_file():
        pytest.skip(f"no corpus for {family} yet")
    fam = load_families(root)[family]
    adapter = VllmAdapter()
    fx = next(
        (f for f in load_fixtures([root / family]) if f.expected and adapter.supports(family, f.reference_model)),
        None,
    )
    if fx is None:
        pytest.skip(f"no supported corpus fixture with an expected parse for {family}")
    pin = (fx.tokenizer.repo, fx.tokenizer.revision) if fx.tokenizer else (fx.reference_model, None)
    worker = Worker(_vllm_python(), _engine_env([pin]))
    try:
        reply = worker.replay(fx.to_dict(), fam.to_dict())
    finally:
        worker.close()
    _check_replay_shape(reply, family, fx.reference_model)


# A tool-call turn rendered at test time through each model's official template
# (tokenize=True, prompt ids sliced off, cut at the first stop id), exactly as
# spec/README.md prescribes for template_render fixtures. Pinned revisions.
RENDER_CASES: list[dict[str, Any]] = [
    {
        "family": "qwen3-xml",
        "repo": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "revision": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
        "stops": ["<|im_end|>"],
    },
    {
        "family": "glm",
        "repo": "zai-org/GLM-4.5-Air",
        "revision": "a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
        "stops": ["<|user|>", "<|observation|>", "<|endoftext|>"],
        "reasoning": True,
    },
    {
        "family": "deepseek",
        "repo": "deepseek-ai/DeepSeek-V3.1",
        "revision": "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
        "stops": ["<\uff5cend\u2581of\u2581sentence\uff5c>"],  # <｜end▁of▁sentence｜>  # noqa: RUF003
        "thinking": False,
    },
    {
        "family": "kimi",
        "repo": "moonshotai/Kimi-K2-Instruct",
        "revision": "fd1984e2b7a3350dbf7305fe73a4ede25c14de50",
        "stops": ["<|im_end|>"],
        "call_id": "functions.get_weather:0",
    },
    {
        "family": "gemma4",
        "repo": "google/gemma-4-E2B-it",
        "revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
        "stops": ["<turn|>", "<|tool_response>"],
        "reasoning": True,
        "thinking": True,
    },
    {
        # mistral_common v13 (Magistral) renders [TOOL_CALLS]name[ARGS]{...} with no
        # [CALL_ID], which is the generated format (v11 history renders add [CALL_ID]).
        "family": "mistral",
        "repo": "mistralai/Magistral-Small-2509",
        "revision": "a31cc96ab10cf19bc42c628fedf1e359e0853c49",
        "stops": ["</s>"],
        "mode": "mistral",
    },
]
RENDER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
RENDER_ARGS = {"city": "Zürich", "unit": "°C 🌤"}
RENDER_REASONING = "The user wants the weather; call the tool."

RENDER_SCRIPT = r"""
import json, sys
case, tools, args, reasoning_text = json.loads(sys.stdin.read())
if case.get("mode") == "mistral":
    from vllm.tokenizers import get_tokenizer
    tok = get_tokenizer(case["repo"], revision=case["revision"], tokenizer_mode="mistral")
else:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(case["repo"], revision=case["revision"], trust_remote_code=case["trust"])
kw = {} if case.get("thinking") is None else {"enable_thinking": case["thinking"], "thinking": case["thinking"]}
def ids(x):
    return list(x["input_ids"] if hasattr(x, "keys") else x)
user = {"role": "user", "content": "What is the weather in Zürich?"}
err = None
for a in (args, json.dumps(args, ensure_ascii=False)):  # some templates take dict args, some JSON text
    fn = {"name": "get_weather", "arguments": a}
    call = {"id": case.get("call_id", "a1b2c3d4e"), "type": "function", "function": fn}
    asst = {"role": "assistant", "content": "", "tool_calls": [call]}
    if case.get("reasoning"):
        asst["reasoning_content"] = reasoning_text
    tail = [{"role": "tool", "tool_call_id": call["id"], "name": "get_weather", "content": "sunny"}]
    try:
        prefix = ids(tok.apply_chat_template([user], tools=tools, add_generation_prompt=True, tokenize=True, **kw))
        full = ids(tok.apply_chat_template([user, asst, *tail], tools=tools, tokenize=True, **kw))
        break
    except Exception as e:
        err = e
else:
    raise SystemExit(f"render failed: {err}")
assert full[: len(prefix)] == prefix, "prompt is not a prefix of the rendered conversation"
out = full[len(prefix):]
stop_ids = {tok.convert_tokens_to_ids(s) for s in case["stops"]}
out = out[: next((i for i, t in enumerate(out) if t in stop_ids), len(out))]
print(json.dumps({"ids": out, "raw": tok.decode(out, skip_special_tokens=False)}, ensure_ascii=False))
"""


def _render(case: dict[str, Any]) -> dict[str, Any]:
    # Prefetch downloads repo code only for the reviewed pins, so nothing else may ask for it.
    case = {**case, "trust": trusts_remote_code(case["repo"], case["revision"])}
    proc = subprocess.run(
        [str(_vllm_python()), "-c", RENDER_SCRIPT],
        input=json.dumps([case, RENDER_TOOLS, RENDER_ARGS, RENDER_REASONING]),
        capture_output=True,
        text=True,
        timeout=600,
        env=_engine_env([(case["repo"], case["revision"])]),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    rendered: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return rendered


@pytest.mark.engine("vllm")
@pytest.mark.parametrize("case", RENDER_CASES, ids=[c["family"] for c in RENDER_CASES])
def test_rendered_tool_call_per_family(worker: Worker, case: dict[str, Any]) -> None:
    rendered = _render(case)
    family, repo = case["family"], case["repo"]
    record: dict[str, Any] = {
        "id": f"{family}/test-render",
        "family": family,
        "models": [repo],
        "spec_version": "0.1",
        "provenance": {
            "kind": "template_render",
            "source_url": f"https://huggingface.co/{repo}/tree/{case['revision']}",
            "revision": case["revision"],
            "license": "NOASSERTION",
            "generator": "tests/adapters/test_vllm.py",
        },
        "tools": RENDER_TOOLS,
        "raw_output": rendered["raw"],
        "output_token_ids": rendered["ids"],
        "tokenizer": {"repo": repo, "revision": case["revision"], "mode": case.get("mode", "hf")},
        "expected": {
            "content": None,
            "reasoning_content": RENDER_REASONING if case.get("reasoning") else None,
            "tool_calls": [{"name": "get_weather", "arguments": RENDER_ARGS}],
        },
        "tags": [],
    }
    if case.get("thinking") is not None:
        record["thinking"] = case["thinking"]
    reply = worker.replay(record, None)
    _check_replay_shape(reply, family, repo)
    expected = [("get_weather", RENDER_ARGS)]
    # Verified by the engine spike: every family parses these renders correctly
    # when not streaming, and when streaming one token per delta.
    assert reply["nonstream"]["exception"] is None
    assert _calls(reply["nonstream"]) == expected, reply["nonstream"]
    assert _calls(reply["streams"]["token"]) == expected, reply["streams"]["token"]
    if case.get("reasoning"):
        assert (reply["nonstream"]["reasoning_content"] or "").strip() == RENDER_REASONING
    assert reply["parser_config"]["tokenizer"]["mode"] == case.get("mode", "hf")
