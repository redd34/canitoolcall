"""``canitoolcall replay``: reading a capture, judging it, and the command end to end (reference adapter)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from core_corpus import sample_family, sample_record
from reference_adapter import BUG_ENV, encode

from canitoolcall.cli import main
from canitoolcall.fixtures import Family, Fixture, load_families, load_fixtures
from canitoolcall.replay import (
    ReplayError,
    after_reasoning,
    judge,
    read_reply,
    read_request,
    resolve_model,
    scan_call_json,
)
from canitoolcall.results import Observation, ParsedToolCall, ParseResult

CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
BROKEN = CALL.replace("}}", "}")
MODEL = "Qwen/Qwen3-0.6B"
TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {}}}},
    }
]
PARIS = ParseResult(tool_calls=(ParsedToolCall("get_weather", '{"city": "Paris"}'),))
TOKYO = ParseResult(tool_calls=(ParsedToolCall("get_weather", '{"city": "Tokyo"}'),))

# --------------------------------------------------------------------------- reading


def _message(arguments: str = '{"city": "Paris"}') -> dict[str, Any]:
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


@pytest.mark.parametrize("field", ["token_ids", "response_token_ids"])
def test_read_json_reply(field: str) -> None:
    choice = {"index": 0, "message": _message(), "finish_reason": "tool_calls", field: [5, 6]}
    body = {"model": "m", "choices": [choice], "usage": {"completion_tokens": 2}}
    reply = read_reply(json.dumps({**body, "system_fingerprint": "vllm-0.34.0-tp2-ab12cd34"}))
    assert (reply.token_ids, reply.streamed, reply.finish_reason) == ((5, 6), False, "tool_calls")
    assert reply.parsed.tool_calls == PARIS.tool_calls
    assert reply.server_version == "0.34.0"
    assert reply.notes == ()


def _sse(*choices: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps({'choices': [c]})}\n\n" for c in choices) + "data: [DONE]\n\n"


def test_read_stream_joins_deltas_and_token_ids() -> None:
    def delta(**fn: str) -> dict[str, Any]:
        return {"tool_calls": [{"index": 0, "function": fn}]}

    reply = read_reply(
        _sse(
            {"index": 0, "delta": {"role": "assistant", "content": ""}},
            {"index": 0, "delta": delta(name="get_weather", arguments='{"city": '), "token_ids": [5]},
            {"index": 0, "delta": delta(arguments='"Paris"}'), "token_ids": [6, 7], "finish_reason": "tool_calls"},
        )
    )
    assert reply.streamed
    assert reply.token_ids == (5, 6, 7)
    assert reply.parsed.tool_calls == PARIS.tool_calls


@pytest.mark.parametrize(
    ("text", "note"),
    [
        (json.dumps({"choices": [{"message": {}, "token_ids": [1]}], "usage": {"completion_tokens": 9}}), "incomplete"),
        (json.dumps({"choices": [{"message": {}}, {"message": {}}]}), "first choice"),
        (_sse({"index": 0, "delta": {}}, {"index": 1, "delta": {}, "finish_reason": "stop"}), "first choice"),
        (_sse({"index": 0, "delta": {"content": "x"}}), "no finish_reason"),
    ],
)
def test_reply_notes_what_is_missing(text: str, note: str) -> None:
    assert any(note in n for n in read_reply(text).notes)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello",
        "[]",
        "{",
        '{"error": {"message": "no"}}',
        '{"choices": [3]}',
        '{"choices": [{"message": {}, "token_ids": ["a"]}]}',
        'data: {"error": {"message": "no"}}\n\n',
        "data: 3\n\n",
    ],
)
def test_unusable_reply_is_refused(text: str) -> None:
    with pytest.raises(ReplayError):
        read_reply(text)


def test_read_request_keeps_what_reaches_the_parser() -> None:
    body = {"model": "m", "tools": TOOLS, "tool_choice": "auto", "chat_template_kwargs": {"enable_thinking": False}}
    request = read_request(body)
    assert (list(request.tools), request.thinking, request.model, request.notes) == (TOOLS, False, "m", ())
    (note,) = read_request({**body, "parallel_tool_calls": False, "stop": ["x"], "skip_special_tokens": True}).notes
    assert note.endswith("parallel_tool_calls, stop")


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"tools": [{"name": "x"}]},
        {"tools": TOOLS, "tool_choice": "required"},
        {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}},
    ],
)
def test_request_that_cannot_be_replayed_is_refused(body: Any) -> None:
    with pytest.raises(ReplayError):
        read_request(body)


def test_resolve_model() -> None:
    family, ref = resolve_model("qwen/qwen3-0.6b")
    assert (family.slug, ref.repo) == ("qwen3-hermes", MODEL)
    assert ref == load_families()["qwen3-hermes"].reference_for(MODEL)

    with pytest.raises(ReplayError, match="--revision"):
        resolve_model("Qwen/Qwen3-8B")
    family, ref = resolve_model("Qwen/Qwen3-8B", revision="abc")
    assert (family.slug, ref.repo, ref.revision) == ("qwen3-hermes", "Qwen/Qwen3-8B", "abc")
    assert "<|im_end|>" in ref.stop_tokens

    with pytest.raises(ReplayError, match="--family"):
        resolve_model("my-served-name")
    family, ref = resolve_model("me/tune", family="mistral", revision="abc")
    assert (family.slug, ref.tokenizer_mode) == ("mistral", "mistral")


# --------------------------------------------------------------------------- evidence in the raw text


@pytest.mark.parametrize(
    ("family", "text", "problem"),
    [
        ("qwen3-hermes", BROKEN, "broken"),
        ("qwen3-hermes", CALL + "\n" + BROKEN, "broken"),
        ("qwen3-hermes", CALL.replace("}}", "}}}"), "extra '}'"),
        ("qwen3-hermes", CALL[: CALL.index("}")], "stops before"),
        ("qwen3-hermes", CALL.replace("Paris", "Pa\nris"), "broken"),
        ("kimi", "<|tool_call_argument_begin|>{'city': 1}<|tool_call_end|>", "broken"),
        ("deepseek", "function<｜tool▁sep｜>get_weather\n```json\n{city: 1}\n```", "broken"),  # noqa: RUF001
        ("deepseek", "get_weather<｜tool▁sep｜>{city: 1}<｜tool▁call▁end｜>", "broken"),  # noqa: RUF001
        ("mistral", "[TOOL_CALLS]get_weather[ARGS]{city: 1}", "broken"),
        ("mistral", '[TOOL_CALLS] [{"name": "a", "arguments": {}},]', "broken"),
        ("llama", '<|python_tag|>{"name": "a", "parameters": {]}', "broken"),
        ("gpt-oss", "<|channel|>commentary to=functions.a <|constrain|>json<|message|>{city: 1}", "broken"),
    ],
)
def test_broken_json_is_found(family: str, text: str, problem: str) -> None:
    _, found = scan_call_json(family, text)
    assert len(found) == 1
    assert problem in found[0]


@pytest.mark.parametrize(
    "text",
    [
        CALL,
        "Write <tool_call> and then the JSON.",
        f"<think>\nMaybe {BROKEN}\n</think>\n\n{CALL}",
        f"<think>\nMaybe {BROKEN}",
        CALL.replace("Paris", "<tool_call>{oops"),
    ],
)
def test_sound_or_uncertain_text_is_not_called_broken(text: str) -> None:
    assert scan_call_json("qwen3-hermes", text)[1] == []


def test_no_correct_fixture_is_called_broken() -> None:
    blamed = [
        f.id
        for f in load_fixtures()
        if f.expected is not None and not f.truncated and scan_call_json(f.family, f.raw_output)[1]
    ]
    assert blamed == []


def test_after_reasoning() -> None:
    assert after_reasoning("<think>a</think>b") == "b"
    assert after_reasoning("a[/THINK]b") == "b"
    assert after_reasoning("<think>a") == ""
    assert after_reasoning("b") == "b"


# --------------------------------------------------------------------------- judging


def _judge(raw: str, nonstream: ParseResult, stream: ParseResult, server: ParseResult | None = None, *tags: str) -> str:
    rec = {**sample_record(), "raw_output": raw, "tools": TOOLS, "tags": list(tags)}
    fixture = Fixture.from_dict({k: v for k, v in rec.items() if k not in ("expected", "output_token_ids")})
    obs = Observation(nonstream, {"one": stream, "token": nonstream})
    return judge(fixture, Family.from_dict(sample_family()), obs, server)[0]


EMPTY = ParseResult()
RAISED = ParseResult(exception="ValueError: x")
SPACED = ParseResult(content="\n\n", tool_calls=PARIS.tool_calls)
LEAKED = ParseResult(content=BROKEN)
BAD_ARGS = ParseResult(tool_calls=(ParsedToolCall("get_weather", ""),))
NOT_JSON = "<tool_call>not json</tool_call>"


@pytest.mark.parametrize(
    ("raw", "nonstream", "stream", "server", "conclusion"),
    [
        (CALL, PARIS, PARIS, None, "none"),
        (CALL, PARIS, SPACED, PARIS, "none"),
        (CALL, PARIS, PARIS, TOKYO, "setup"),
        (CALL, PARIS, EMPTY, None, "parser"),
        (CALL, PARIS, EMPTY, TOKYO, "parser"),
        (CALL, RAISED, RAISED, None, "parser"),
        (BROKEN, EMPTY, EMPTY, None, "model"),
        (BROKEN, EMPTY, PARIS, None, "model_and_parser"),
        (CALL, EMPTY, EMPTY, None, "unclear"),
        (CALL, ParseResult(content=CALL), ParseResult(content=CALL), None, "unclear"),
        (CALL, BAD_ARGS, BAD_ARGS, None, "unclear"),
        (NOT_JSON, ParseResult(content=NOT_JSON), EMPTY, None, "unclear"),
        (CALL, ParseResult(content=CALL), EMPTY, None, "parser"),
        ("Hello.", ParseResult(content="Hello."), ParseResult(content="Hello."), None, "none"),
    ],
)
def test_conclusion(
    raw: str, nonstream: ParseResult, stream: ParseResult, server: ParseResult | None, conclusion: str
) -> None:
    assert _judge(raw, nonstream, stream, server) == conclusion


def test_cut_off_reply_blames_nobody() -> None:
    assert _judge(BROKEN[:-20], LEAKED, PARIS, None, "truncated") == "truncated"


# --------------------------------------------------------------------------- the command


def _run(tmp_path: Path, spec: str, env: dict[str, str], *args: str, **files: Any) -> int:
    argv = ["replay", "--engine", spec, *(f"--env={k}={v}" for k, v in env.items())]
    for name, value in files.items():
        path = tmp_path / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        argv += [f"--{name}", str(path)]
    return main([*argv, *args])


def _reply(raw: str, **choice: Any) -> dict[str, Any]:
    return {
        "model": MODEL,
        "choices": [{"message": _message(), "finish_reason": "tool_calls", "token_ids": encode(raw), **choice}],
    }


def test_replay_reproduces_the_servers_reply(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    request = {"model": "served-name", "tools": TOOLS}
    args = ("--model", MODEL, "--server-version", "0.9")
    rc = _run(tmp_path, reference_adapter_spec, reference_env, *args, request=request, response=_reply(CALL))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "conclusion: no problem found" in out
    assert "your server (without streaming): same as above" in out
    assert "your server runs 0.9, this replay ran 1.0" in out


def test_replay_blames_a_parser_that_contradicts_itself(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    env = {**reference_env, BUG_ENV: "drop-one"}
    rc = _run(tmp_path, reference_adapter_spec, env, "--json", tools=TOOLS, response=_reply(CALL))
    report = json.loads(capsys.readouterr().out)
    assert (rc, report["conclusion"]) == (1, "parser")
    assert report["streams"]["one"]["tool_calls"] == []
    assert report["raw_output"] == CALL


def test_replay_text_drops_the_stop_token_and_escapes_control_characters(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    text = "a\x1b[31mb<|im_end|>\n"
    rc = _run(tmp_path, reference_adapter_spec, reference_env, "--model", MODEL, tools=TOOLS, text=text)
    out = capsys.readouterr().out
    assert rc == 0
    assert "| a\\x1b[31mb\n" in out
    assert "im_end" not in out
    assert "\x1b" not in out


def test_replay_reads_a_length_finish_as_cut_off(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    reply = _reply(CALL[:-20], finish_reason="length")
    assert _run(tmp_path, reference_adapter_spec, reference_env, tools=TOOLS, response=reply) == 1
    assert "cut off by its token limit" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "files", "message"),
    [
        ((), {"tools": TOOLS}, "--response"),
        ((), {"text": CALL}, "--tools"),
        ((), {"tools": TOOLS, "text": CALL}, "--model"),
        (("--model", MODEL), {"tools": TOOLS, "text": ""}, "empty"),
        ((), {"tools": TOOLS, "response": _reply(CALL, token_ids=None)}, "return_token_ids"),
        ((), {"tools": "{", "response": _reply(CALL)}, "not valid JSON"),
        (("--model", "zai-org/GLM-4.5"), {"tools": TOOLS, "text": CALL}, "implements only"),
        (("--engine", "ollama"), {"tools": TOOLS, "text": CALL}, "use vllm or sglang"),
    ],
)
def test_unusable_input_exits_2_with_advice(
    tmp_path: Path,
    reference_adapter_spec: str,
    reference_env: dict[str, str],
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
    files: dict[str, Any],
    message: str,
) -> None:
    assert _run(tmp_path, reference_adapter_spec, reference_env, *args, **files) == 2
    assert message in capsys.readouterr().err
