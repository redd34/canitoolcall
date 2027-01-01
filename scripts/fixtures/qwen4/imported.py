"""Qwen4 fixtures copied from SGLang's and Ollama's test suites.

Each item quotes the raw output verbatim from its source (line-anchored at the pinned
commit) and states the parse a correct parser must produce. ``build.py`` adds token ids
by encoding the raw text with the reference tokenizer: ``<tool_call>``, ``</tool_call>``
and ``</think>`` become their control ids, which is what the model emits.

Sources:

* SGLang (Apache-2.0) ``test/registered/unit/function_call/test_qwen4_detector.py`` at
  tag v1.0.1. Its inputs are the text after the reasoning, so they are replayed with
  thinking off.
* Ollama (MIT) ``model/parsers/qwen4_test.go`` at tag v0.40.26.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from _shared.core import Provenance, Tool, tool

SGLANG_SHA = "48602b700b00aab999a28a1925c8012bec4c604a"
OLLAMA_SHA = "e26e8ad74e547a85e3c723c7410cee2ffe87cedf"
GENERATOR = "scripts/fixtures/qwen4/imported.py"


def sglang(lines: str) -> Provenance:
    path = "test/registered/unit/function_call/test_qwen4_detector.py"
    url = f"https://github.com/sgl-project/sglang/blob/{SGLANG_SHA}/{path}#{lines}"
    return Provenance("engine_test", url, SGLANG_SHA, "Apache-2.0", GENERATOR, attribution="SGLang contributors")


def ollama(lines: str) -> Provenance:
    url = f"https://github.com/ollama/ollama/blob/{OLLAMA_SHA}/model/parsers/qwen4_test.go#{lines}"
    return Provenance("engine_test", url, OLLAMA_SHA, "MIT", GENERATOR, attribution="Copyright (c) Ollama (MIT)")


@dataclass
class Item:
    name: str
    raw: str
    tools: list[Tool]
    provenance: Provenance
    tags: list[str]
    content: str | None
    reasoning: str | None
    calls: list[tuple[str, dict[str, Any]]]
    notes: str
    thinking: bool = False
    vendor_agrees: bool = True
    """Whether the vendor's reference parser returns the expected values (checked both ways)."""

    def expected(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "reasoning_content": self.reasoning,
            "tool_calls": [{"name": n, "arguments": a} for n, a in self.calls],
        }


# The tools the two test files declare (only those a fixture uses).
TEST_FN = tool("test_fn", None, {"s": {"type": "string"}, "i": {"type": "integer"}})
PING = tool("ping", None, {})
FORECAST = tool("get_forecast", None, {"city": {"type": "string"}, "days": {"type": "integer"}}, ["city", "days"])
WEATHER = tool("get_weather", None, {"city": {"type": "string"}})
UV = tool("set_uv_threshold", None, {"index": {"type": "integer"}})


def _call(name: str, **params: str) -> str:
    """The SGLang test's own helper (L48-L53), which its inputs are written with."""
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


ITEMS = [
    Item(
        "sglang-crlf-line-endings",
        _call("test_fn", s="hello", i="3").replace("\n", "\r\n"),
        [TEST_FN],
        sglang("L230-L235"),
        ["single-call", "x-crlf"],
        None,
        None,
        [("test_fn", {"s": "hello", "i": 3})],
        "Every markup line ends with CRLF. The vendor's reference parser accepts \\r?\\n around each tag, so the \\r "
        "is markup here and not part of a value.",
    ),
    Item(
        "sglang-prose-between-and-after-calls",
        "pre " + _call("test_fn", s="a") + " mid " + _call("ping") + " post",
        [TEST_FN, PING],
        sglang("L256-L261"),
        ["parallel-calls", "text-before-call", "text-after-call", "empty-arguments", "x-policy"],
        "pre  mid  post",
        None,
        [("test_fn", {"s": "a"}), ("ping", {})],
        "The encoder never writes text after a call, and the vendor's reference parser drops it. SGLang's test and "
        "this suite's content rule keep it (spec/README.md, Expected results).",
        vendor_agrees=False,
    ),
    Item(
        "sglang-missing-close-parameter-before-function",
        "<tool_call>\n<function=test_fn>\n<parameter=s>\nok\n</function>\n</tool_call>",
        [TEST_FN],
        sglang("L290-L295"),
        ["single-call", "malformed"],
        None,
        None,
        [("test_fn", {"s": "ok"})],
        "</parameter> is missing, but </function> ends the value, so it must be recovered (docs/formats/recovery.md "
        "section 1). The vendor's reference parser returns the call with no arguments.",
        vendor_agrees=False,
    ),
    Item(
        "sglang-missing-close-parameter-before-parameter",
        "<tool_call>\n<function=get_forecast>\n<parameter=city>\nBeijing\n<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>",
        [FORECAST],
        sglang("L296-L302"),
        ["single-call", "malformed"],
        None,
        None,
        [("get_forecast", {"city": "Beijing", "days": 3})],
        "</parameter> is missing, but the next declared parameter opens on its own line, so both values must be "
        "recovered (docs/formats/recovery.md section 1). The vendor's reference parser merges them into one value.",
        vendor_agrees=False,
    ),
    Item(
        "ollama-reasoning-text-two-calls",
        "Need weather and UV for Montréal.</think>I'll check both."
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=set_uv_threshold>\n<parameter=index>\n5\n</parameter>\n</function>\n</tool_call>",
        [WEATHER, UV],
        ollama("L34-L38"),
        ["parallel-calls", "text-before-call", "reasoning", "reasoning-prefilled", "unicode", "numeric-arguments"],
        "I'll check both.",
        "Need weather and UV for Montréal.",
        [("get_weather", {"city": "Montréal"}), ("set_uv_threshold", {"index": 5})],
        "The test replays this output at every split.",
        thinking=True,
    ),
]
