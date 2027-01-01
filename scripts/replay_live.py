"""Try ``canitoolcall replay`` on replies from a real local server.

    uv run python scripts/replay_live.py vllm --base-url http://127.0.0.1:8000 --out captures/

Sends a fixed set of requests to the server (Qwen3-0.6B unless --model says
otherwise), saves every request and reply as docs/replay.md describes, and
replays each one through the pinned engine. The replies come from the server's
own tokens, so on the same version a clean replay has to match what it returned.

Prints one line per capture, then the ones to look at: a reply the replay does
not reproduce, a reply from another engine version, a forced text with the wrong
conclusion, or a capture that could not be replayed although it should be.
Exits 1 if there is one. ``--replay-only`` replays the saved captures again.

Only talks to a server on this machine. Needs the engine environment.
"""

from __future__ import annotations

import argparse
import json
import socket
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from canitoolcall.adapters import engine_python
from canitoolcall.fixtures import repo_root
from canitoolcall.lookup import clean
from canitoolcall.probe import guarded_opener
from canitoolcall.replay import REPLAY_ENGINES, ReplayError, read_reply, read_request, replay_capture, resolve_model
from canitoolcall.runner import WorkerClient


def _tool(name: str, description: str, required: tuple[str, ...] = (), **properties: Any) -> dict[str, Any]:
    parameters = {"type": "object", "properties": properties, "required": list(required)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TEXT = {"type": "string"}
WEATHER = _tool("get_weather", "Get the current weather in a city", ("city",), city=TEXT)
TIME = _tool("get_time", "Get the current time", ())
WRITE = _tool("write_file", "Write text to a file", ("path", "text"), path=TEXT, text=TEXT)
EVENT = _tool(
    "create_event",
    "Create a calendar event",
    ("title", "attendees"),
    title=TEXT,
    attendees={"type": "array", "items": {"type": "object", "properties": {"name": TEXT, "age": {"type": "integer"}}}},
    remote={"type": "boolean"},
)
TOOLS = [WEATHER, TIME, WRITE, EVENT]
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def _ask(text: str, **fields: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}], "tools": TOOLS, **fields}


REQUESTS: dict[str, dict[str, Any]] = {
    "single": _ask("What is the weather in Paris?"),
    "single-no-thinking": _ask("What is the weather in Paris?", **NO_THINKING),
    "no-arguments": _ask("What time is it now? Use a tool.", **NO_THINKING),
    "parallel": _ask("What is the weather in Paris, in Tokyo and in Lima? Call the tool once per city."),
    "parallel-no-thinking": _ask("Get the weather in Paris and in Tokyo. Call the tool once per city.", **NO_THINKING),
    "parallel-off": _ask(
        "Get the weather in Paris and in Tokyo. Call the tool once per city.", parallel_tool_calls=False, **NO_THINKING
    ),
    "nested": _ask(
        "Create a remote event called Launch with the attendees Ana (31) and Bo (45).",
        **NO_THINKING,
    ),
    "unicode": _ask(
        'Write this text to notes.txt, exactly: "Zoë said: 你好 🎉"\nsecond line\tafter a tab \\ backslash',
        **NO_THINKING,
    ),
    "code": _ask("Write a Python hello world with a main function to hello.py. Use the tool.", **NO_THINKING),
    "answer": _ask("What is 2 + 2? Answer without tools."),
    "answer-no-thinking": _ask("Say hello in one short sentence. Do not use tools.", **NO_THINKING),
    "no-tools": {"messages": [{"role": "user", "content": "Name three colours."}]},
    "text-and-call": _ask("First write one sentence to greet me, then get the weather in Paris.", **NO_THINKING),
    "after-tool-result": {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18 degrees, rain"},
        ],
        "tools": TOOLS,
    },
    "cut-in-reasoning": _ask("What is the weather in Paris?", max_tokens=20),
    "cut-in-call": _ask("What is the weather in Paris?", max_tokens=14, **NO_THINKING),
    "sampled-1": _ask("Plan my day in Rome: check the weather and create an event.", temperature=1.3, seed=1),
    "sampled-2": _ask("Plan my day in Rome: check the weather and create an event.", temperature=1.3, seed=2),
    "reasoning-hidden": _ask("What is the weather in Paris?", include_reasoning=False),
}

_CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'

FORCED: dict[str, tuple[str, tuple[str, ...]]] = {
    "forced-call": (_CALL, ("none",)),
    "forced-broken-call": (_CALL.replace("}}", "}"), ("model", "model_and_parser")),
    "forced-broken-after-text": ("Sure! " + _CALL.replace("}}", "}"), ("model", "model_and_parser")),
    "forced-unknown-tool": (_CALL.replace("get_weather", "delete_file"), ("model", "model_and_parser")),
    "forced-code-block": ('```json\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n```', ("unclear",)),
    "forced-example": (
        'Write it like <tool_call>{"name": "my_tool", "arguments": {}}</tool_call> in your reply.',
        ("unclear", "parser"),
    ),
    "forced-markup-in-argument": (
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "a.html", '
        '"text": "<think>a</think> <tool_call>b</tool_call>"}}\n</tool_call>',
        ("none", "unclear", "parser"),
    ),
}
"""Texts a small model does not write when asked, and the conclusions that are right for them.

Constrained decoding makes the model write them, so they still arrive as the
server's own tokens. vLLM only: SGLang 1.0.0 cannot do this on a Mac, and we
have not tried its request format on another machine.
"""


def _body(name: str) -> dict[str, Any]:
    if name not in FORCED:
        return REQUESTS[name]
    return _ask("What is the weather in Paris?", **NO_THINKING, structured_outputs={"choice": [FORCED[name][0]]})


NO_IDS = {"vllm": ("reasoning-hidden",), "sglang": ()}
"""Requests whose replies have no token ids, so replay has to refuse them."""


def capture(base_url: str, model: str, name: str, stream: bool, out: Path) -> None:
    body = {"model": model, "temperature": 0, "max_tokens": 1024, "return_token_ids": True, **_body(name)}
    if stream:
        body |= {"stream": True, "stream_options": {"include_usage": True}}
    folder = out / f"{name}{'.stream' if stream else ''}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        # Ignores proxies and refuses redirects, so the request stays on this machine.
        with guarded_opener(socket.create_connection).open(request, timeout=600) as r:
            reply = r.read()
    except urllib.error.HTTPError as e:
        reply = e.read()
    (folder / "response").write_bytes(reply)


def other_version(notes: tuple[str, ...]) -> bool:
    return any(note.startswith("your server runs ") for note in notes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=REPLAY_ENGINES)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", type=Path, required=True, help="folder for the captures")
    ap.add_argument("--parallel", type=int, default=4, help="requests in flight at once")
    ap.add_argument("--replay-only", action="store_true", help="replay what --out already holds")
    args = ap.parse_args()
    if urlsplit(args.base_url).hostname not in ("127.0.0.1", "localhost", "::1"):
        ap.error("--base-url must be a server on this machine")

    if args.replay_only:
        if not any(args.out.glob("*/request.json")):
            ap.error(f"no captures in {args.out}")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            ap.error("--out is not empty: use a new folder, so that old captures are not counted")
        modes = (False, True) if args.engine == "vllm" else (False,)  # SGLang rejects return_token_ids on a stream
        names = [*REQUESTS, *FORCED] if args.engine == "vllm" else [*REQUESTS]
        with ThreadPoolExecutor(args.parallel) as pool:
            jobs = [
                pool.submit(capture, args.base_url, args.model, name, stream, args.out)
                for name in names
                for stream in modes
            ]
            for job in jobs:
                job.result()

    family, ref = resolve_model(args.model)
    counts: Counter[str] = Counter()
    look_at: list[str] = []
    with WorkerClient(args.engine, engine_python(args.engine, repo_root()), {"HF_HUB_OFFLINE": "1"}) as client:
        for folder in sorted(p.parent for p in args.out.glob("*/request.json")):
            name = folder.name.removesuffix(".stream")
            no_ids = name in NO_IDS[args.engine]
            reply = None
            try:
                request = read_request(json.loads((folder / "request.json").read_text(encoding="utf-8")))
                reply = read_reply((folder / "response").read_text(encoding="utf-8"))
                report = replay_capture(client, family, ref, request, reply=reply)
            except ReplayError as e:
                counts["refused"] += 1
                print(f"{folder.name:30} refused            {clean(e)}")
                if not (no_ids and reply is not None and reply.token_ids is None):
                    look_at.append(folder.name)
                continue
            counts[report.conclusion] += 1
            calls = ", ".join(tc.name for tc in reply.parsed.tool_calls) or "-"
            matches = "matches" if report.server_matches else "DIFFERS"
            print(f"{folder.name:30} {report.conclusion:17} {matches}  {len(reply.token_ids or ()):4} ids  {calls}")
            for finding in report.findings:
                print(f"{'':30}   {finding.code}: {clean(finding.detail)}")
            for note in report.notes:
                print(f"{'':30}   note: {clean(note)}")
            right = FORCED.get(name)
            if right and (report.raw_output != right[0] or report.conclusion not in right[1]):
                print(f"{'':30}   expected {' or '.join(right[1])} for {clean(right[0])!r}")
                look_at.append(folder.name)
            elif no_ids or not report.server_matches or other_version(report.notes):
                look_at.append(folder.name)
    print(f"\n{client.hello()['engine']} {client.hello()['version']}: {dict(sorted(counts.items()))}")
    print(f"look at: {', '.join(look_at) or 'none'}")
    return 1 if look_at else 0


if __name__ == "__main__":
    raise SystemExit(main())
