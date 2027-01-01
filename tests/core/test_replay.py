"""``canitoolcall replay``: reading a capture, judging it, and the command end to end (reference adapter)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from core_corpus import sample_family, sample_record
from reference_adapter import BUG_ENV, encode

from canitoolcall.cli import main
from canitoolcall.fixtures import Family, Fixture, load_families, load_fixtures
from canitoolcall.replay import (
    ReplayError,
    Request,
    after_reasoning,
    judge,
    read_reply,
    read_request,
    replay_capture,
    resolve_model,
    scan_calls,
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
TOOL_NAMES = ["get_weather"]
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
        '{"choices": ' + "[" * 100_000,
    ],
)
def test_unusable_reply_is_refused(text: str) -> None:
    with pytest.raises(ReplayError):
        read_reply(text)


@pytest.mark.parametrize(
    ("text", "cut_off"),
    [
        (_sse({"index": 0, "delta": {}, "finish_reason": "stop"}), False),
        (_sse({"index": 0, "delta": {}, "finish_reason": "length"}), True),
        (_sse({"index": 0, "delta": {}, "finish_reason": "abort"}), True),
        (_sse({"index": 0, "delta": {}, "finish_reason": "error"}), True),
        (_sse({"index": 0, "delta": {}}), True),
        (json.dumps({"choices": [{"message": {}, "token_ids": [1]}], "usage": {"completion_tokens": 9}}), True),
    ],
)
def test_incomplete_reply_counts_as_cut_off(text: str, cut_off: bool) -> None:
    assert read_reply(text).cut_off is cut_off


def test_reply_with_odd_values_is_read() -> None:
    choice = {"index": 0, "delta": {"content": "a\u2028b"}, "finish_reason": "stop"}
    data = json.dumps({"choices": [choice], "system_fingerprint": 5, "model": 3}, ensure_ascii=False)
    reply = read_reply(f"data: {data}\n\n")
    assert (reply.parsed.content, reply.server_version, reply.model) == ("a\u2028b", None, None)


def test_read_request_keeps_what_reaches_the_parser() -> None:
    body = {"model": "m", "tools": TOOLS, "tool_choice": "auto", "chat_template_kwargs": {"enable_thinking": False}}
    request = read_request(body)
    assert (list(request.tools), request.thinking, request.model, request.changed) == (TOOLS, False, "m", ())
    body |= {"parallel_tool_calls": False, "stop": ["x"], "skip_special_tokens": True}
    assert read_request(body).changed == ("parallel_tool_calls", "stop")


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"tools": [{"name": "x"}]},
        {"tools": [{"type": "custom", "function": {"name": "x"}}]},
        {"tools": [{"type": "function", "function": {"name": "x", "parameters": "oops"}}]},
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
        ("qwen3-hermes", "Sure! " + BROKEN, "broken"),
        ("qwen3-hermes", BROKEN.replace("get_weather", "get_wether"), "broken"),
        ("qwen3-hermes", BROKEN.replace("Paris", "</think>"), "broken"),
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
    found = scan_calls(family, text, TOOL_NAMES).problems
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
        "To call a tool, reply with <tool_call>{...}</tool_call> tags.",
        'Use this form:\n<tool_call>{"name": <name>, "arguments": <args>}</tool_call>',
        'Write <tool_call>{"name": "my_tool", "arguments": {x}}</tool_call> in your reply.',
        'Use this form:\n<tool_call>{"name": "my_tool", "arguments": {...}}</tool_call>',
    ],
)
def test_sound_or_uncertain_text_is_not_called_broken(text: str) -> None:
    assert scan_calls("qwen3-hermes", text, TOOL_NAMES).problems == ()


def test_no_correct_fixture_is_called_broken() -> None:
    blamed = []
    for f in load_fixtures():
        names = [t["function"]["name"] for t in f.tools]
        if f.expected is not None and not f.truncated and scan_calls(f.family, f.raw_output, names).problems:
            blamed.append(f.id)
    assert blamed == []


def test_call_without_arguments_is_not_only_the_parsers_fault() -> None:
    # From a live vLLM 0.35.0 server that ran with the wrong tool parser.
    raw = '<tool_call>\n{"name": "get_weather", "parameters": {"city": "Paris"}}'
    streamed = ParseResult(tool_calls=(ParsedToolCall("get_weather", ""),))
    assert _judge(raw, ParseResult(content=raw), streamed) == "model_and_parser"
    assert _judge(raw, PARIS, PARIS) == "none"  # SGLang reads "parameters" too


def test_runaway_nesting_is_the_models_problem() -> None:
    raw = CALL.replace('{"city": "Paris"}', "[" * 100_000)  # RecursionError up to Python 3.13, bad JSON after
    assert len(scan_calls("qwen3-hermes", raw, TOOL_NAMES).problems) == 1


def test_nothing_is_blamed_when_no_tools_were_offered() -> None:
    assert scan_calls("qwen3-hermes", BROKEN, []).problems == ()


def test_called_names_are_found_in_every_format() -> None:
    """Each family's marker pattern finds the names of a correct call (JSON and other formats)."""
    seen: dict[str, bool] = {}
    for f in load_fixtures():
        if f.expected and f.expected.tool_calls and not f.truncated:
            offered = [t["function"]["name"] for t in f.tools]
            found = scan_calls(f.family, f.raw_output, offered).names
            called = {c.name for c in f.expected.tool_calls}
            seen[f.family] = seen.get(f.family, False) or bool(called & set(found))
    assert len(seen) == 13
    assert [family for family, ok in seen.items() if not ok] == []


def _renamed(fixture: Fixture, name: str) -> tuple[str, list[str]] | None:
    """The raw text and offered names with the first called tool renamed everywhere."""
    assert fixture.expected is not None
    old = fixture.expected.tool_calls[0].name
    if len(old) < 4:  # too short to replace safely
        return None
    offered = [t["function"]["name"].replace(old, name) for t in fixture.tools]
    return fixture.raw_output.replace(old, name), offered


@pytest.mark.parametrize("name", ["fs:read", "web/search", "a.b-c_d"])
def test_punctuation_in_a_tool_name_does_not_make_it_unknown(name: str) -> None:
    checked, wrong = 0, []
    for f in load_fixtures():
        if f.expected and f.expected.tool_calls and not f.truncated and (renamed := _renamed(f, name)):
            text, offered = renamed
            names = scan_calls(f.family, text, offered).names
            checked += 1
            if names and name in offered and not set(names) & set(offered):
                wrong.append((f.id, names))
    assert checked > 200
    assert wrong == []


def test_missing_brace_is_found_in_every_correct_hermes_call() -> None:
    checked = 0
    for f in load_fixtures(families=["qwen3-hermes"]):
        offered = [t["function"]["name"] for t in f.tools]
        if (
            f.expected
            and f.expected.tool_calls
            and not f.truncated
            and scan_calls(f.family, f.raw_output, offered).sound
        ):
            head, close, tail = f.raw_output.rpartition("</tool_call>")
            cut = head.rstrip()
            assert cut.endswith("}"), f.id
            assert scan_calls(f.family, cut[:-1] + close + tail, offered).problems, f.id
            checked += 1
    assert checked > 10


def test_after_reasoning() -> None:
    assert after_reasoning("<think>a</think>b") == "b"
    assert after_reasoning("a[/THINK]b") == "b"
    assert after_reasoning("<think>a") == ""
    assert after_reasoning("b") == "b"
    assert after_reasoning('<think>a</think>{"text": "<think>"}') == '{"text": "<think>"}'
    assert after_reasoning('{"text": "<think>"}') == '{"text": "<think>"}'


# --------------------------------------------------------------------------- judging


def _judge(
    raw: str,
    nonstream: ParseResult,
    stream: ParseResult,
    server: ParseResult | None = None,
    *tags: str,
    streamed: bool = False,
    changed: Sequence[str] = (),
) -> str:
    rec = {**sample_record(), "raw_output": raw, "tools": TOOLS, "tags": list(tags)}
    fixture = Fixture.from_dict({k: v for k, v in rec.items() if k not in ("expected", "output_token_ids")})
    obs = Observation(nonstream, {"one": stream, "token": nonstream})
    return judge(fixture, Family.from_dict(sample_family()), obs, server, streamed, changed)[0]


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


@pytest.mark.parametrize(
    "raw",
    [
        'Sure:\n```json\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n```',
        '<toolcall>{"name": "get_weather"}</toolcall>',
        "get_weather(city='Paris')",
        '```json\n{"tool": "get_weather", "parameters": {"city": "Paris"}}\n```',
        "<get_weather><city>Paris</city></get_weather>",
        f"<think>I will call it.\n{CALL}",
    ],
)
def test_call_in_a_form_the_parser_does_not_know_is_not_a_clean_result(raw: str) -> None:
    got = ParseResult(content=raw)
    assert _judge(raw, got, got) == "unclear"


def test_tool_that_was_not_offered_is_the_models_fault() -> None:
    raw = CALL.replace("get_weather", "fetch_weather")
    unknown = ParseResult(tool_calls=(ParsedToolCall("fetch_weather", '{"city": "Paris"}'),))
    assert _judge(raw, unknown, unknown) == "model"
    assert _judge(raw, EMPTY, ParseResult(content='"arguments": {}}')) == "model_and_parser"


def test_call_markup_inside_an_argument_is_not_an_unknown_tool() -> None:
    raw = "[TOOL_CALLS]get_weather[ARGS]" + json.dumps({"city": "[TOOL_CALLS]other[ARGS]{}"})
    rec = {**sample_record(), "family": "mistral", "raw_output": raw, "tools": TOOLS}
    fixture = Fixture.from_dict({k: v for k, v in rec.items() if k not in ("expected", "output_token_ids")})
    dropped = Observation(EMPTY, {"one": EMPTY})
    assert judge(fixture, load_families()["mistral"], dropped)[0] == "unclear"


def test_example_of_a_call_in_prose_is_not_blamed_on_the_model() -> None:
    raw = 'Write it like <tool_call>{"name": "my_tool", "arguments": {}}</tool_call> in your reply.'
    example = ParseResult(tool_calls=(ParsedToolCall("my_tool", "{}"),))
    assert _judge(raw, example, example) == "unclear"


def test_unknown_tool_next_to_a_known_one_is_mentioned() -> None:
    raw = CALL + "\n" + CALL.replace("get_weather", "fetch_weather")
    rec = {**sample_record(), "raw_output": raw, "tools": TOOLS}
    fixture = Fixture.from_dict({k: v for k, v in rec.items() if k not in ("expected", "output_token_ids")})
    family = Family.from_dict(sample_family())
    conclusion, findings, _ = judge(fixture, family, Observation(PARIS, {"one": EMPTY}))
    assert conclusion == "parser"
    assert any("fetch_weather" in f.detail for f in findings)


def test_marker_inside_an_argument_does_not_hide_broken_json() -> None:
    raw = "<think>\nhm\n</think>\n\n" + BROKEN.replace("Paris", "<think>")
    assert _judge(raw, EMPTY, PARIS) == "model_and_parser"


TWO = ParseResult(reasoning_content="r", tool_calls=PARIS.tool_calls * 2)
FIRST = ParseResult(reasoning_content="r", tool_calls=PARIS.tool_calls)


@pytest.mark.parametrize(
    ("server", "changed", "conclusion"),
    [
        (FIRST, (), "setup"),
        (FIRST, ("parallel_tool_calls",), "none"),
        (ParseResult(tool_calls=TWO.tool_calls), ("include_reasoning",), "none"),
        (PARIS, ("parallel_tool_calls", "include_reasoning"), "none"),
        (TOKYO, ("parallel_tool_calls",), "setup"),
        (FIRST, ("stop",), "unclear"),
    ],
)
def test_request_fields_can_explain_a_different_server_reply(
    server: ParseResult, changed: tuple[str, ...], conclusion: str
) -> None:
    assert _judge(CALL + "\n" + CALL, TWO, TWO, server, changed=changed) == conclusion


def test_streamed_reply_is_compared_with_the_streaming_parses() -> None:
    raw = CALL + "\n" + CALL
    fixture = Fixture.from_dict({**{k: v for k, v in sample_record().items() if k != "expected"}, "raw_output": raw})
    obs = Observation(TWO, {"one": FIRST})
    family = Family.from_dict(sample_family())
    assert judge(fixture, family, obs, FIRST, True)[2] is True
    assert judge(fixture, family, obs, FIRST, False)[2] is False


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
    assert "the reply is cut off" in capsys.readouterr().out


def test_replay_allows_for_the_request(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    request = {"model": MODEL, "tools": TOOLS, "parallel_tool_calls": False}
    response = _reply(CALL + "\n" + CALL)  # the server kept only the first call
    rc = _run(tmp_path, reference_adapter_spec, reference_env, request=request, response=response)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "can change the parse: parallel_tool_calls" in out


def test_replay_of_a_broken_off_stream_blames_nobody(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    response = _sse({"index": 0, "delta": {"content": "x"}, "token_ids": encode(BROKEN)})
    args = ("--model", MODEL)
    assert _run(tmp_path, reference_adapter_spec, reference_env, *args, tools=TOOLS, response=response) == 1
    assert "conclusion: the reply is cut off" in capsys.readouterr().out


def test_replay_output_is_safe_to_print(
    tmp_path: Path, reference_adapter_spec: str, reference_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    message = {"role": "assistant", "content": "a\ud800\x9b31m\u202e"}
    files = {"tools": TOOLS, "response": _reply("Hello.", message=message)}
    assert _run(tmp_path, reference_adapter_spec, reference_env, **files) == 1
    assert "a\\ud800\\x9b31m\\u202e" in capsys.readouterr().out
    assert _run(tmp_path, reference_adapter_spec, reference_env, "--json", **files) == 1
    assert capsys.readouterr().out.isascii()

    stream = 'data: {"error": {"message": "\\u009b31m\\u202e"}}\n\n'
    assert _run(tmp_path, reference_adapter_spec, reference_env, tools=TOOLS, response=stream) == 2
    assert "\\x9b31m\\u202e" in capsys.readouterr().err


class Client:
    """A worker whose tokenizer knows none of the ids."""

    startup_timeout_s = 1.0

    def hello(self) -> dict[str, Any]:
        return {"engine": "vllm", "version": "0", "tokens_per_step": "many"}

    def request(self, msg: dict[str, Any], timeout: float) -> dict[str, Any]:
        assert msg["op"] == "decode"
        return {"ok": True, "text": "", "last": ""}


def test_token_ids_of_another_model_are_refused() -> None:
    reply = read_reply(json.dumps(_reply("", token_ids=[999_999])))
    with pytest.raises(ReplayError, match="right model"):
        replay_capture(Client(), *resolve_model(MODEL), Request(tuple(TOOLS)), reply=reply)  # type: ignore[arg-type]


def test_mistral_text_without_token_ids_is_refused() -> None:
    family, ref = resolve_model("mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    with pytest.raises(ReplayError, match="token ids"):
        replay_capture(Client(), family, ref, Request(tuple(TOOLS)), text="[TOOL_CALLS]a[ARGS]{}")  # type: ignore[arg-type]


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
