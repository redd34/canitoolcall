"""Broken replies, slow servers and odd keys: one bad exchange must not lose or falsify the rest of the report."""

from __future__ import annotations

import contextlib
import json
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from canitoolcall import cli
from canitoolcall import probe as probe_module
from canitoolcall.probe import (
    BUILTIN_SCENARIOS,
    EQUIVALENCE_CHECK,
    MalformedReply,
    ProbeOutcome,
    ProbeReport,
    ProbeRequestError,
    chat_response,
    probe,
)

SECRET = "sk-test-DO-NOT-LEAK-0123456789"
SINGLE = [s for s in BUILTIN_SCENARIOS if s.id == "single-call"]
NO_CALL = [s for s in BUILTIN_SCENARIOS if s.id == "no-call"]
ARGS = '{"city": "Paris"}'
CALL = {"index": 0, "id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ARGS}}
ITEM = {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": ARGS}


def _only(report: ProbeReport, *, stream: bool) -> ProbeOutcome:
    (o,) = [o for o in report.outcomes if o.stream == stream and o.check != EQUIVALENCE_CHECK]
    return o


# --------------------------------------------------------------------------- malformed replies


def _message(**msg: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]}


def _delta(**delta: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]}


CHAT_BODIES: list[tuple[Any, str]] = [
    ([], "reply body is list, not an object"),
    (b"null", "reply body is NoneType"),
    ({"choices": {"a": 1}}, "choices is dict, not a list"),
    ({"choices": [None]}, "choice is NoneType"),
    ({"choices": [{"message": "hi"}]}, "message is str"),
    (_message(tool_calls={"id": 1}), "tool_calls is dict"),
    (_message(tool_calls=[None]), "tool call 0 is NoneType"),
    (_message(tool_calls=[{**CALL, "function": "get_weather"}]), "tool call 0: function is str, not an object"),
    (_message(tool_calls=[{**CALL, "function": {"name": {"a": 1}, "arguments": ARGS}}]), "function name is dict"),
    (_message(tool_calls=[{**CALL, "id": 5}]), "id is int, not a string"),
    (_message(tool_calls=[CALL], content=[{"type": "text", "text": "<tool_call>"}]), "content is list, not a string"),
    (_message(tool_calls=[CALL], reasoning_content={"t": "<think>"}), "reasoning_content is dict"),
    ({"choices": [{"message": {"content": "x"}, "finish_reason": ["length"]}]}, "finish_reason is list"),
]
CHAT_CHUNKS: list[tuple[Any, str]] = [
    ([], "stream chunk is list"),
    ("null", "stream chunk is NoneType"),
    ({"choices": ["x"]}, "choice is str"),
    ({"choices": [{"delta": "hi"}]}, "delta is str"),
    (_delta(tool_calls="x"), "tool_calls is str"),
    (_delta(tool_calls=[None]), "tool-call delta is NoneType"),
    (_delta(tool_calls=[{**CALL, "function": {"name": 5}}]), "function name is int"),
    (_delta(tool_calls=[{**CALL, "index": False}]), "without an integer 'index'"),
    (_delta(tool_calls=[{**CALL, "index": -3}]), "negative index -3"),
    (_delta(tool_calls=[CALL], content=[{"text": "<tool_call>"}]), "content is list"),
]
RESPONSES_BODIES: list[tuple[Any, str]] = [
    ([], "reply body is list"),
    ({"output": [None]}, "output item is NoneType"),
    ({"output": [{"type": "message", "content": "hi"}]}, "output item content is str, not a list"),
    ({"output": [{"type": "message", "content": [{"type": "output_text", "text": 5}]}]}, "output_text text is int"),
    ({"output": [{**ITEM, "name": {"a": 1}}]}, "function name is dict"),
    ({"output": [{**ITEM, "call_id": 5}]}, "call_id is int"),
    ({"status": {"a": 1}, "output": [ITEM]}, "response status is dict"),
]
RESPONSES_EVENTS: list[tuple[Any, str]] = [
    ([], "stream event is list"),
    ({"type": "response.output_item.added", "output_index": 0, "item": "x"}, "item is str"),
    (
        {"type": "response.output_item.added", "output_index": 0, "item": {**ITEM, "arguments": {"city": "Paris"}}},
        "arguments is dict",
    ),
    ({"type": "response.output_text.delta", "output_index": 0, "delta": ["<tool_call>"]}, "delta is list"),
    ({"type": "response.completed", "response": "x"}, "response is str"),
    ({"type": "response.completed", "response": {"output": {"a": 1}}}, "output is dict"),
    ({"type": "response.completed", "response": {"output": [None]}}, "output item is NoneType"),
]
SHAPES = [
    *(pytest.param("chat", False, raw, problem) for raw, problem in CHAT_BODIES),
    *(pytest.param("chat", True, [raw, "[DONE]"], problem) for raw, problem in CHAT_CHUNKS),
    *(pytest.param("responses", False, raw, problem) for raw, problem in RESPONSES_BODIES),
    *(pytest.param("responses", True, [raw], problem) for raw, problem in RESPONSES_EVENTS),
]


@pytest.mark.parametrize(("api", "stream", "raw", "problem"), SHAPES)
def test_a_malformed_reply_is_a_failure(mock_openai: Any, api: Any, stream: bool, raw: Any, problem: str) -> None:
    mock_openai.override("single-call", stream=stream, raw=raw)
    report = probe(mock_openai.base_url, "m", scenarios=SINGLE, apis=(api,))
    o = _only(report, stream=stream)
    assert o.status == "fail" and problem in (o.detail or ""), o.detail
    assert _only(report, stream=not stream).status == "pass"


@pytest.mark.parametrize("depth", [1_500, 100_000])
def test_arguments_nested_too_deeply_are_a_failure(mock_openai: Any, depth: int) -> None:
    nested = f'{{"city": {"[" * depth}{"]" * depth}}}'
    mock_openai.override("single-call", tool_calls=(("get_weather", nested),), fragment=depth)
    report = probe(mock_openai.base_url, "m", scenarios=SINGLE)
    assert report.summary() == {"pass": 0, "fail": 2, "error": 0, "skip": 1}
    assert "nested too deeply" in (_only(report, stream=False).detail or "")


def test_a_malformed_follow_up_is_a_failure(mock_openai: Any) -> None:
    mock_openai.override("call-id-roundtrip/followup", raw={"choices": ["x"]})
    chosen = [s for s in BUILTIN_SCENARIOS if s.id == "call-id-roundtrip"]
    (o,) = probe(mock_openai.base_url, "m", scenarios=chosen, stream_modes=(False,)).outcomes
    assert o.status == "fail" and "follow-up" in (o.detail or "") and "choice is str" in (o.detail or "")


def test_one_bad_reply_does_not_lose_the_report(mock_openai: Any, capsys: pytest.CaptureFixture[str]) -> None:
    mock_openai.override("no-call", stream=False, raw={"choices": [None]})
    assert cli.main(["probe", "--base-url", mock_openai.base_url, "--model", "m"]) == cli.EXIT_FAILURES
    out = capsys.readouterr().out
    assert "summary: 28 pass, 1 fail, 0 error, 1 skip" in out
    assert "no-call [non-stream] fail: choice is NoneType, not an object" in out


def test_a_bug_in_the_probe_is_an_error_without_the_message(mock_openai: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any) -> Any:
        raise KeyError("quoted reply")

    monkeypatch.setattr(probe_module, "_judge", broken)
    o = _only(probe(mock_openai.base_url, "m", scenarios=SINGLE, stream_modes=(False,)), stream=False)
    assert o.status == "error" and "KeyError" in (o.detail or "") and "quoted reply" not in (o.detail or "")


@pytest.mark.parametrize(
    "raw",
    [b"<html>", b'{"choices": ' + b"[" * 200_000, b'{"choices": ' + b"9" * 5_000 + b"}"],
    ids=["html", "deep", "huge-int"],
)
def test_a_body_that_is_not_json_stays_an_error(mock_openai: Any, raw: bytes) -> None:
    mock_openai.override("single-call", raw=raw)
    o = _only(probe(mock_openai.base_url, "m", scenarios=SINGLE, stream_modes=(False,)), stream=False)
    assert o.status == "error" and (o.detail or "").startswith("unreadable response: ")


# --------------------------------------------------------------------------- error fields and final text


def test_a_null_error_field_in_stream_chunks_is_no_error(mock_openai: Any) -> None:
    mock_openai.override("single-call", stream=True, raw=[{**_delta(tool_calls=[CALL]), "error": None}, "[DONE]"])
    assert _only(probe(mock_openai.base_url, "m", scenarios=SINGLE), stream=True).status == "pass"


def test_an_error_object_in_a_stream_is_an_error(mock_openai: Any) -> None:
    partial = {"choices": [{"index": 0, "delta": {"content": "4"}}]}
    error = {"object": "error", "message": "out of memory", "code": 500}
    mock_openai.override("no-call", stream=True, raw=[partial, error, "[DONE]"])
    o = _only(probe(mock_openai.base_url, "m", scenarios=NO_CALL), stream=True)
    assert o.status == "error" and "out of memory" in (o.detail or "")


@pytest.mark.parametrize("event", ["response.output_item.done", "response.completed"])
@pytest.mark.parametrize(
    ("item", "where"),
    [
        ({"type": "message", "content": [{"type": "output_text", "text": "42</tool_call>"}]}, "marker '</tool_call>'"),
        ({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "<think>x"}]}, "marker '<think>'"),
    ],
)
def test_a_leak_only_in_the_final_events_fails(mock_openai: Any, event: str, item: Any, where: str) -> None:
    done = {"type": event, "output_index": 0, "item": item, "response": {"status": "completed", "output": [item]}}
    text = {"type": "response.output_text.delta", "output_index": 0, "delta": "42"}
    end = {"type": "response.completed", "response": {"status": "completed", "output": []}}
    events = [text, done] if event == "response.completed" else [text, done, end]
    mock_openai.override("no-call", stream=True, raw=events)
    o = _only(probe(mock_openai.base_url, "m", scenarios=NO_CALL, apis=("responses",)), stream=True)
    assert o.status == "fail" and where in (o.detail or "") and event in (o.detail or "")


# --------------------------------------------------------------------------- transport and time


@contextlib.contextmanager
def _raw_server(answer: Callable[[socket.socket], None]) -> Iterator[str]:
    """A loopback server that reads one request per connection, then lets ``answer`` write to the socket."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn, contextlib.suppress(OSError):
                data = b""
                while b"\r\n\r\n" not in data:
                    data += conn.recv(65536)
                head, _, body = data.partition(b"\r\n\r\n")
                size = int(next(h for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")).split()[1])
                while len(body) < size:
                    body += conn.recv(65536)
                answer(conn)

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/v1"
    finally:
        listener.close()


@pytest.mark.parametrize("fault", ["stall", "reset"])
def test_an_error_body_that_never_arrives_still_reports_the_status(fault: str) -> None:
    def answer(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 100\r\n\r\nabc")
        time.sleep(0.2 if fault == "reset" else 1.0)
        if fault == "reset":
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

    with _raw_server(answer) as url:
        o = _only(probe(url, "m", scenarios=SINGLE, stream_modes=(False,), timeout_s=0.5), stream=False)
    assert o.status == "error" and "HTTP 502 Bad Gateway" in (o.detail or "")


def test_a_stream_that_never_ends_stops_at_twice_the_timeout() -> None:
    def answer(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        chunk = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'a '}}]})}\n\n".encode()
        for _ in range(200):  # 10 s, each gap far shorter than the timeout
            conn.sendall(chunk)
            time.sleep(0.05)

    with _raw_server(answer) as url:
        t0 = time.monotonic()
        o = _only(probe(url, "m", scenarios=NO_CALL, stream_modes=(True,), timeout_s=0.5), stream=True)
        elapsed = time.monotonic() - t0
    assert o.status == "error" and "overall deadline" in (o.detail or "")
    assert 1.0 <= elapsed < 6


@pytest.mark.parametrize(
    ("url", "asked", "workers"),
    [
        ("http://localhost:1/v1", None, 1),
        ("http://127.0.0.1:1/v1", None, 1),
        ("http://0.0.0.0:1/v1", None, 1),
        ("http://127.0.0.1:1/v1", 3, 3),
        ("https://api.example.com/v1", None, 4),
        ("http://192.168.0.5:1/v1", None, 4),
    ],
)
def test_a_server_on_this_machine_gets_one_request_at_a_time(
    monkeypatch: pytest.MonkeyPatch, url: str, asked: int | None, workers: int
) -> None:
    pools: list[int] = []

    class Pool(probe_module.ThreadPoolExecutor):
        def __init__(self, max_workers: int) -> None:
            pools.append(max_workers)
            super().__init__(max_workers)

    monkeypatch.setattr(probe_module, "ThreadPoolExecutor", Pool)
    probe(url, "m", scenarios=(), concurrency=asked)
    assert pools == [workers]


# --------------------------------------------------------------------------- keys


@pytest.mark.parametrize("stream", [False, True])
def test_chat_response_never_raises_the_key(mock_openai: Any, stream: bool) -> None:
    # The second text puts the key across the 300-character cut of a quoted error.
    for text in (f"bad key {SECRET}", "x" * 270 + SECRET):
        error = {"error": {"message": text}}
        mock_openai.override("single-call", raw=[error] if stream else error)
        with pytest.raises(ProbeRequestError) as e:
            chat_response(mock_openai.base_url, "m", SINGLE[0], stream=stream, api_key=SECRET)
        assert "***" in str(e.value) and SECRET[:8] not in str(e.value)


def test_malformed_reply_is_a_request_error_for_python_callers(mock_openai: Any) -> None:
    mock_openai.override("single-call", raw=[])
    with pytest.raises(MalformedReply, match="reply body is list"):
        chat_response(mock_openai.base_url, "m", SINGLE[0], stream=False, api_key=SECRET)


@pytest.mark.parametrize("key", [SECRET + "\n", "ab\x0b\n" + SECRET, "é" + SECRET, SECRET + "\t"])
def test_a_key_that_cannot_be_sent_is_refused_before_any_request(
    mock_openai: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    for call in (
        lambda: probe(mock_openai.base_url, "m", api_key=key),
        lambda: chat_response(mock_openai.base_url, "m", SINGLE[0], stream=False, api_key=key),
    ):
        with pytest.raises(ValueError, match="the API key contains") as e:
            call()
        assert SECRET not in str(e.value)
    monkeypatch.setenv("CANITOOLCALL_TEST_KEY", key)
    argv = ["probe", "--base-url", mock_openai.base_url, "--model", "m", "--api-key-env", "CANITOOLCALL_TEST_KEY"]
    assert cli.main(argv) == cli.EXIT_ERROR
    printed = capsys.readouterr()
    assert "$CANITOOLCALL_TEST_KEY" in printed.err and SECRET not in printed.out + printed.err
    assert not mock_openai.requests


# --------------------------------------------------------------------------- printing


class _Terminal:
    """Just enough of a text stream that can only write cp1252."""

    encoding = "cp1252"

    def __init__(self) -> None:
        self.data = b""

    def write(self, text: str) -> int:
        self.data += text.encode(self.encoding)
        return len(text)

    def flush(self) -> None:
        pass


def test_unusual_characters_do_not_lose_the_report(
    mock_openai: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_openai.override("unicode-args", tool_calls=(("save_note", '{"title": "x", "body": "y"}'),))
    mock_openai.override("no-call", stream=False, raw=b'{"choices": [{"message": {"content": "42 \\ud83d"}}]}')
    mock_openai.override("no-call", stream=True, raw=['{"error": {"message": "bad \\ud83d token"}}'])
    terminal = _Terminal()
    monkeypatch.setattr("sys.stdout", terminal)
    path = tmp_path / "report.json"
    argv = ["probe", "--base-url", mock_openai.base_url, "--model", "m", "--json", str(path)]
    assert cli.main(argv) == cli.EXIT_FAILURES
    shown = terminal.data.decode("cp1252")
    assert r"argument values lost ['\u6771\u4eac'" in shown and r"bad \ud83d token" in shown
    rows = json.loads(path.read_text(encoding="utf-8"))["outcomes"]
    assert any(r["observed"] and r["observed"]["content"] == "42 \ud83d" for r in rows)


def test_a_server_cannot_draw_on_the_terminal(mock_openai: Any) -> None:
    mock_openai.override("no-call", status=500, error_body="\x1b[2J\x1b[31mX\u202e\nsummary: 30 pass, 0 fail\n")
    text = probe(mock_openai.base_url, "m", scenarios=NO_CALL).render_text()
    assert "\x1b" not in text and "\u202e" not in text and r"\x1b[2J" in text
    assert [line for line in text.splitlines() if line.startswith("summary:")] == [
        "summary: 0 pass, 0 fail, 2 error, 1 skip"
    ]
