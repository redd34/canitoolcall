"""``canitoolcall replay`` on real engines, with replies serialized by each engine's own response classes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from canitoolcall.cli import main
from canitoolcall.fixtures import Fixture, load_fixtures

VLLM = pytest.param("vllm", marks=pytest.mark.engine("vllm"))
SGLANG = pytest.param("sglang", marks=pytest.mark.engine("sglang"))
IM_END = 151645
"""Qwen3's stop token, which servers include in the returned ids."""

EMIT = {
    "vllm": """
import json, sys
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse, ChatCompletionResponseStreamChoice, ChatCompletionStreamResponse)
d = json.load(sys.stdin)
usage = {"prompt_tokens": 1, "total_tokens": 1 + len(d["ids"]), "completion_tokens": len(d["ids"])}
if not d["stream"]:
    choice = {"index": 0, "message": d["message"], "finish_reason": "tool_calls", "token_ids": d["ids"]}
    out = ChatCompletionResponse(model=d["model"], choices=[choice], usage=usage).model_dump_json()
else:
    m, n = d["message"], len(d["ids"]) // 2
    calls = [{"index": i, **c} for i, c in enumerate(m["tool_calls"])]
    parts = [({"reasoning": m["reasoning"]}, d["ids"][:n], None), ({"tool_calls": calls}, d["ids"][n:], "tool_calls")]
    chunks = [ChatCompletionStreamResponse(model=d["model"], choices=[ChatCompletionResponseStreamChoice(
        index=0, delta=delta, token_ids=ids, finish_reason=end)]) for delta, ids, end in parts]
    out = "".join(f"data: {c.model_dump_json(exclude_unset=True)}\\n\\n" for c in chunks) + "data: [DONE]\\n\\n"
print("@@" + json.dumps(out))
""",
    "sglang": """
import json, sys
from sglang.srt.entrypoints.openai.protocol import ChatCompletionResponse
d = json.load(sys.stdin)
m = {**d["message"], "reasoning_content": d["message"]["reasoning"]}
choice = {"index": 0, "message": m, "finish_reason": "tool_calls", "response_token_ids": d["ids"]}
usage = {"prompt_tokens": 1, "total_tokens": 1 + len(d["ids"]), "completion_tokens": len(d["ids"])}
out = ChatCompletionResponse(id="x", model=d["model"], choices=[choice], usage=usage).model_dump_json()
print("@@" + json.dumps(out))
""",
}


def _fixture() -> Fixture:
    return next(
        f
        for f in load_fixtures(families=["qwen3-hermes"])
        if f.reference_model == "Qwen/Qwen3-0.6B"
        and f.output_token_ids
        and f.expected
        and f.expected.tool_calls
        and f.expected.reasoning_content
        and not f.truncated
    )


def _emit(python: Path, engine: str, fx: Fixture, stream: bool) -> str:
    assert fx.expected is not None and fx.output_token_ids is not None
    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
        for i, c in enumerate(fx.expected.tool_calls)
    ]
    message = {
        "role": "assistant",
        "content": fx.expected.content,
        "reasoning": fx.expected.reasoning_content,
        "tool_calls": calls,
    }
    ids = [*fx.output_token_ids, IM_END]
    body = {"ids": ids, "message": message, "model": fx.reference_model, "stream": stream}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": "-1"}
    done = subprocess.run(
        [str(python), "-c", EMIT[engine]], input=json.dumps(body), capture_output=True, text=True, env=env, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith("@@"))
    return str(json.loads(line[2:]))


def _replay(tmp_path: Path, capsys: pytest.CaptureFixture[str], engine: str, *args: str, **files: str) -> Any:
    for name, value in files.items():
        (tmp_path / name).write_text(value, encoding="utf-8")
    argv = [x for name in files for x in (f"--{name}", str(tmp_path / name))]
    rc = main(["replay", "--engine", engine, "--env", "HF_HUB_OFFLINE=1", "--json", *argv, *args])
    captured = capsys.readouterr()
    assert rc in (0, 1), captured.err
    return json.loads(captured.out)


@pytest.mark.parametrize(
    ("engine", "stream"),
    [
        pytest.param("vllm", False, marks=pytest.mark.engine("vllm")),
        pytest.param("vllm", True, marks=pytest.mark.engine("vllm")),
        pytest.param("sglang", False, marks=pytest.mark.engine("sglang")),
    ],
)
def test_reply_in_the_engines_own_format_is_reproduced(
    engine: str, stream: bool, engine_python_for: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _fixture()
    response = _emit(engine_python_for, engine, fx, stream)
    report = _replay(tmp_path, capsys, engine, response=response, tools=json.dumps([dict(t) for t in fx.tools]))
    assert report["raw_output"] == fx.raw_output  # decoded from the ids, stop token removed
    assert report["conclusion"] == "none", report["findings"]
    assert report["server"]["matches"] is True
    assert report["server"]["streamed"] is stream
    assert report["notes"] == []


@pytest.mark.parametrize("engine", [VLLM, SGLANG])
def test_broken_call_names_the_model_and_the_parser(
    engine: str, engine_python_for: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _fixture()
    text = '<think>\nhm\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}\n</tool_call>'
    tools = json.dumps([dict(t) for t in fx.tools])
    report = _replay(tmp_path, capsys, engine, "--model", fx.reference_model, text=text, tools=tools)
    assert report["conclusion"] == "model_and_parser"
    assert [f["code"] for f in report["findings"]][:2] == ["model_json", "modes_differ"]
