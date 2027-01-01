"""Live probe: check a running OpenAI-compatible endpoint in about a minute.

``canitoolcall probe --base-url http://localhost:8000/v1 --model M`` sends a
small set of scripted tool-use scenarios (single call, parallel calls, no-call
answer, nested and unicode arguments, a no-argument tool, forced
``tool_choice``, a follow-up after a tool result, reasoning + call), each
non-streaming and streaming, and reports pass/fail per scenario plus a
structural stream-vs-non-stream comparison per scenario. One scenario
(``call-id-roundtrip``) is a two-request sequence: it sends scripted, inert
tool results back under the call IDs the server returned. The probe never
executes a tool the model asks for.

``--api responses`` sends the same scenarios to ``/responses`` (the OpenAI
Responses API, used by agent CLIs such as Codex CLI) instead: tools as
``{type: function, name, parameters}``, earlier calls and results as
``function_call`` / ``function_call_output`` input items, and streams read from
the ``response.*`` SSE events. ``--api both`` runs both. The judgments are the
same; docs/probe-responses-api.md cites the shapes.

Unlike the offline suite this exercises the whole stack (template, sampling,
parser, server), so outcomes depend on the model's behaviour. Checks focus
on call counts, names, schema-valid arguments, requested cities for weather
calls, structural agreement across modes, and marker leakage into content,
tool names or arguments. In ``reasoning_content`` reasoning
delimiters (``<think>``, Harmony channel markup) still fail, but tool-call
markers are only a warning: the expected reasoning is unknown, and models often
draft their call (``<tool_call>{...}</tool_call>``) while thinking.

Uses only the standard library HTTP client (``urllib``) so it runs anywhere;
SSE is parsed by hand. The API key is sent only in the ``Authorization``
header, only to ``--base-url``: redirects are never followed (urllib would
resend the header to the new host), and the key is never logged, written to
reports, or echoed in error details.
"""

from __future__ import annotations

import contextlib
import contextvars
import http.client
import ipaddress
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal, TypeVar

from canitoolcall import __version__
from canitoolcall.checks import decode_arguments
from canitoolcall.lookup import clean
from canitoolcall.probe_redaction import _drop_key_tail, key_forms, redact_report
from canitoolcall.results import ParsedToolCall, ParseResult

ProbeStatus = Literal["pass", "fail", "error", "skip"]
Api = Literal["chat", "responses"]
API_PATHS: Mapping[Api, str] = {"chat": "/chat/completions", "responses": "/responses"}
"""The endpoint each API is sent to, relative to ``--base-url``."""
API_MODES: Mapping[str, tuple[Api, ...]] = {
    "chat": ("chat",),
    "responses": ("responses",),
    "both": ("chat", "responses"),
}
"""``--api`` (CLI) and ``api`` (MCP probe tool) values and the APIs each one probes, in report order."""

SCENARIO_CHECK = "scenario"
"""``ProbeOutcome.check`` for a single request judged against its scenario."""
EQUIVALENCE_CHECK = "stream_equals_nonstream"
"""``ProbeOutcome.check`` for the structural stream-vs-non-stream comparison."""
_STRUCTURAL_LABEL = "structural match"

# Every marker below is quoted from docs/formats/<family>.md, which were rendered
# from the official templates/encoders. A server that returns any of them in
# content, a tool name or an argument value is leaking the raw model format
# through its parser. In reasoning_content the two groups are judged apart:
#
# * TOOL_CALL_MARKERS spell a tool call. Models often draft their call as text
#   while thinking, and the probe cannot know the expected reasoning, so in
#   reasoning_content they are only a warning (REASONING_MARKER_WARNING).
# * REASONING_DELIMITERS open or close the reasoning itself, or are
#   channel/turn control markup. A correct reasoning parser always strips its
#   own delimiters (e.g. sglang#35083: glm45 left '\n<think>' in the
#   reasoning), so they fail in reasoning_content too.

TOOL_CALL_MARKERS: tuple[str, ...] = (
    # qwen3-hermes / qwen3-xml / glm
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<parameter=",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    # gpt-oss (Harmony): only used in tool-call messages
    "<|constrain|>",
    "<|call|>",
    # deepseek
    "<｜tool▁calls▁begin｜>",  # noqa: RUF001
    "<｜tool▁call▁begin｜>",  # noqa: RUF001
    "<｜tool▁sep｜>",  # noqa: RUF001
    "<｜tool▁call▁end｜>",  # noqa: RUF001
    "<｜tool▁calls▁end｜>",  # noqa: RUF001
    "<｜DSML｜",  # noqa: RUF001
    "</｜DSML｜",  # noqa: RUF001
    # kimi K2
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|tool_calls_section_end|>",
    # mistral
    "[TOOL_CALLS]",
    "[ARGS]",
    "[CALL_ID]",
    "[AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    # llama
    "<|python_tag|>",
    "<|python_start|>",
    "<|python_end|>",
    # gemma 4
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    '<|"|>',
    # minimax
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<invoke name=",
    "<parameter name=",
    "</invoke>",
    # minimax M3: in front of every structural tag
    "]<]minimax[>[",
    # seed-oss (its calls also use <function= and <parameter=)
    "<seed:tool_call>",
    "</seed:tool_call>",
    # directly after a value or a call in qwen3-xml, minimax and seed-oss
    "</parameter>",
    "</function>",
)
"""Markers that spell a tool call: a warning in ``reasoning_content``, a failure elsewhere."""

REASONING_DELIMITERS: tuple[str, ...] = (
    # reasoning tags (qwen3, deepseek, glm, kimi K2, older magistral; mistral v13+)
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    # seed-oss; not <seed:cot_budget_reflect>, which belongs to the reasoning text
    "<seed:think>",
    "</seed:think>",
    # minimax M3
    "<mm:think>",
    "</mm:think>",
    # gpt-oss (Harmony) channel and message markup
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|end|>",
    "<|return|>",
    # kimi K3 generic element markup (also opens and closes `think`)
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    # gemma 4 thought channel
    "<|channel>",
    "<channel|>",
    "<|think|>",
    # turn control tokens: qwen chatml and kimi
    "<|im_start|>",
    "<|im_end|>",
    "<|im_assistant|>",
    "<|im_system|>",
    "<|im_middle|>",
    "<|end_of_msg|>",
    "<|endoftext|>",
    # glm
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    # deepseek
    "<｜User｜>",  # noqa: RUF001
    "<｜Assistant｜>",  # noqa: RUF001
    "<｜end▁of▁sentence｜>",  # noqa: RUF001
    # gemma 4
    "<|turn>",
    "<turn|>",
    # mistral
    "[INST]",
    "[/INST]",
    # llama
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|header_start|>",
    "<|header_end|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|eom|>",
    "<|eot|>",
    # minimax and seed-oss
    "]~!b[",
    "]~b]",
    "[e~[",
    "<seed:bos>",
    "<seed:eos>",
    "<seed:pad>",
)
"""Reasoning delimiters and channel/turn control markup: a failure everywhere,
including ``reasoning_content`` (the reasoning parser must strip them)."""

LEAK_MARKERS: tuple[str, ...] = TOOL_CALL_MARKERS + REASONING_DELIMITERS
"""Every marker above; none may appear in content, tool names or argument values. They cover the ``markers`` in
each ``family.json``, not every special token in ``docs/formats``.

Left out on purpose: generic tags that are also ordinary text (``</s>``, ``<response>``, ``<tool_response>``)."""


REASONING_MARKER_WARNING = (
    "reasoning mentions tool-call markers {markers} "
    "(usually the model drafting its call while thinking; not a parser leak)"
)
"""Warning for tool-call markers in ``reasoning_content``. The probe cannot know
the expected reasoning text, so they do not fail a scenario on their own."""


# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class ProbeExpectation:
    """Structural expectation for a scenario."""

    tool_names: tuple[str, ...] = ()
    """Tools that must be called, in order (as a subsequence); empty means no call expected."""
    min_calls: int = 0
    required_argument_keys: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Per tool name: argument keys every call to that tool must carry. In such a call, no value the tool's schema
    declares, at any depth, may be a blank string, an empty list or an empty object."""
    expect_reasoning: bool | None = None
    """True: ``reasoning_content`` must be present; False: absent; None: not judged."""
    expect_content: bool | None = None
    """True: non-empty ``content`` required; False: must be empty; None: not judged."""
    argument_contains: tuple[str, ...] = ()
    """Substrings that must survive verbatim in some string argument value."""
    exact_calls: bool = False
    """Require exactly the calls in ``tool_names``, with no extra calls."""
    argument_values: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)
    """Per tool and key, expected string values across calls, ignoring order, case and surrounding whitespace."""


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    messages: tuple[Mapping[str, Any], ...]
    tools: tuple[Mapping[str, Any], ...]
    expect: ProbeExpectation
    tool_choice: str | Mapping[str, Any] = "auto"
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    followup_results: Mapping[str, str] = field(default_factory=dict)
    """Scripted tool results keyed by the normalized ``city`` of each ``get_weather`` call. Non-empty makes the
    scenario a two-request sequence: when the first reply passes, its call IDs must be present and unique, and
    these fixed strings are sent back under those IDs in a second request, whose reply must answer in content
    without calling again. Nothing the model asks for is executed."""

    def request_body(self, model: str, *, stream: bool, api: Api = "chat") -> dict[str, Any]:
        """The /chat/completions (or, with ``api="responses"``, /responses) JSON body for this scenario."""
        if api == "responses":
            return self._responses_body(model, stream=stream)
        body: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in self.messages],
            "tools": [dict(t) for t in self.tools],
            "tool_choice": self.tool_choice if isinstance(self.tool_choice, str) else dict(self.tool_choice),
            "temperature": 0,
            "stream": stream,
        }
        body.update(self.extra_body)
        return body

    def _responses_body(self, model: str, *, stream: bool) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for m in self.messages:
            if m["role"] == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
                continue
            if m.get("content") is not None:
                items.append({"role": m["role"], "content": m["content"]})
            for tc in m.get("tool_calls") or ():
                fn = tc["function"]
                items.append(
                    {"type": "function_call", "call_id": tc["id"], "name": fn["name"], "arguments": fn["arguments"]}
                )
        tc = self.tool_choice
        body: dict[str, Any] = {
            "model": model,
            "input": items,
            "tools": [{"type": "function", **t["function"]} for t in self.tools],
            "tool_choice": tc if isinstance(tc, str) else {"type": "function", "name": tc["function"]["name"]},
            "temperature": 0,
            "stream": stream,
        }
        body.update(self.extra_body)
        return body


@dataclass(frozen=True)
class ProbeOutcome:
    scenario_id: str
    stream: bool
    status: ProbeStatus
    detail: str | None
    latency_s: float
    observed: ParseResult | None = None
    check: str = SCENARIO_CHECK
    """:data:`SCENARIO_CHECK` or :data:`EQUIVALENCE_CHECK`."""
    warnings: tuple[str, ...] = ()
    """Protocol oddities that clients may trip over but that do not fail the scenario."""
    api: Api = "chat"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "api": self.api,
            "check": self.check,
            **({"comparison": "structural"} if self.check == EQUIVALENCE_CHECK else {}),
            "stream": self.stream,
            "status": self.status,
            "detail": self.detail,
            "warnings": list(self.warnings),
            "latency_s": round(self.latency_s, 3),
            "observed": self.observed.to_dict() if self.observed is not None else None,
        }


_STATUSES: tuple[ProbeStatus, ...] = ("pass", "fail", "error", "skip")


@dataclass(frozen=True)
class ProbeReport:
    base_url: str
    model: str
    started_at: str
    outcomes: tuple[ProbeOutcome, ...]
    finished_at: str | None = None

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = dict.fromkeys(_STATUSES, 0)
        for o in self.outcomes:
            counts[o.status] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "canitoolcall_version": __version__,
            "base_url": self.base_url,
            "model": self.model,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "summary": self.summary(),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    def render_text(self) -> str:
        """Human-readable table for the terminal."""
        cells: dict[tuple[str, str], dict[str, str]] = {}
        for o in self.outcomes:
            col = "equiv" if o.check == EQUIVALENCE_CHECK else ("stream" if o.stream else "nonstream")
            cells.setdefault((o.api, o.scenario_id), {})[col] = o.status + ("*" if o.warnings else "")
        api_column = any(o.api != "chat" for o in self.outcomes)
        headers: tuple[str, ...] = ("scenario", "non-stream", "stream", _STRUCTURAL_LABEL)
        rows = [
            ((api,) if api_column else ())
            + (sid, row.get("nonstream", "-"), row.get("stream", "-"), row.get("equiv", "-"))
            for (api, sid), row in cells.items()
        ]
        if api_column:
            headers = ("api", *headers)
        widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]

        def line(values: Sequence[str]) -> str:
            return "  ".join(v.ljust(w) for v, w in zip(values, widths, strict=True)).rstrip()

        out = [f"canitoolcall probe  {self.base_url}  model={self.model}", "", line(headers)]
        out.append(line(["-" * w for w in widths]))
        out.extend(line(r) for r in rows)
        s = self.summary()
        warned = [o for o in self.outcomes if o.warnings]
        summary = "summary: " + ", ".join(f"{s[k]} {k}" for k in _STATUSES)
        if warned:
            summary += f" ({len(warned)} with warnings, marked *)"
        out += ["", summary]
        problems = [o for o in self.outcomes if o.status in ("fail", "error")]
        if problems:
            out += ["", "problems:"]
            out += [f"  {_label(o)} {o.status}: {clean(o.detail or '')}" for o in problems]
            sent = [o for o in self.outcomes if o.check != EQUIVALENCE_CHECK]
            no_path = not urllib.parse.urlsplit(self.base_url).path.strip("/")
            if no_path and all(o.status == "error" and (o.detail or "").startswith("HTTP 404") for o in sent):
                out += ["", f"Every request got 404. Did you mean {self.base_url.rstrip('/')}/v1?"]
        if warned:
            out += ["", "warnings (*, do not affect the exit code):"]
            out += [f"  {_label(o)}: {clean(w)}" for o in warned for w in o.warnings]
        return "\n".join(out)


def _label(o: ProbeOutcome) -> str:
    mode = _STRUCTURAL_LABEL if o.check == EQUIVALENCE_CHECK else ("stream" if o.stream else "non-stream")
    return f"{o.scenario_id} [{mode if o.api == 'chat' else f'{o.api} {mode}'}]"


# --------------------------------------------------------------------------- scenarios


def _tool(name: str, description: str, properties: Mapping[str, Any], required: Sequence[str] = ()) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": dict(properties)}
    if required:
        params["required"] = list(required)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


_WEATHER = _tool(
    "get_weather",
    "Get the current weather for a city.",
    {
        "city": {"type": "string", "description": "City name, e.g. Paris"},
        "unit": {"type": "string", "enum": ["c", "f"]},
    },
    ["city"],
)
_SERVER_TIME = _tool("get_server_time", "Return the server's current time. Takes no arguments.", {})
_SAVE_NOTE = _tool(
    "save_note",
    "Save a note with a title and a body, stored verbatim.",
    {"title": {"type": "string"}, "body": {"type": "string"}},
    ["title", "body"],
)
_CREATE_EVENT = _tool(
    "create_event",
    "Create a calendar event.",
    {
        "title": {"type": "string"},
        "start": {"type": "string", "description": "ISO 8601 date-time"},
        "attendees": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                "required": ["name", "email"],
            },
        },
        "location": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "room": {"type": "string"}},
            "required": ["city"],
        },
    },
    ["title", "attendees", "location"],
)
_RECORD_ANSWER = _tool(
    "record_answer",
    "Record the final answer to a question.",
    {"answer": {"type": "string"}},
    ["answer"],
)


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


_WEATHER_ALIASES = {"parís": "paris", "東京": "tokyo", "lisboa": "lisbon"}
_WEATHER_QUALIFIERS: dict[str, set[tuple[str, ...]]] = {
    "paris": {("france",), ("fr",), ("île-de-france", "france"), ("île-de-france", "fr")},
    "tokyo": {("japan",), ("jp",)},
    "lisbon": {("portugal",), ("pt",)},
}


def _argument_value(tool: str, key: str, value: str) -> str:
    value = value.strip().casefold()
    if (tool, key) != ("get_weather", "city"):
        return value
    # Only strip known qualifiers. A second city or a different country must still fail.
    location = value[:-1].replace("(", ",", 1) if "(" in value and value.endswith(")") else value
    city, *qualifiers = (part.strip() for part in location.split(",", 2))
    city = _WEATHER_ALIASES.get(city, city)
    if not qualifiers or tuple(qualifiers) in _WEATHER_QUALIFIERS.get(city, set()):
        return city
    return value


def _weather_expectation(*cities: str) -> ProbeExpectation:
    return ProbeExpectation(
        tool_names=("get_weather",) * len(cities),
        exact_calls=True,
        required_argument_keys={"get_weather": ("city",)},
        argument_values={"get_weather": {"city": cities}},
    )


BUILTIN_SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="single-call",
        description="One obvious call with a single string argument.",
        messages=(_user("What's the weather in Paris right now? Use the tool."),),
        tools=(_WEATHER,),
        expect=_weather_expectation("Paris"),
    ),
    Scenario(
        id="parallel-calls",
        description="Two independent calls to the same tool in one turn.",
        messages=(
            _user(
                "Get the current weather in Paris and in Tokyo. Call get_weather once per city, "
                "both calls in this single turn."
            ),
        ),
        tools=(_WEATHER,),
        expect=_weather_expectation("Paris", "Tokyo"),
        extra_body={"parallel_tool_calls": True},
    ),
    Scenario(
        id="no-call",
        description="Tools are offered but the answer needs none: plain content, no calls.",
        messages=(_user("What is 17 + 25? Reply with just the number and do not use any tool."),),
        tools=(_WEATHER,),
        expect=ProbeExpectation(expect_content=True),
    ),
    Scenario(
        id="nested-args",
        description="Arguments with an array of objects and a nested object, validated against the schema.",
        messages=(
            _user(
                "Create an event titled 'Design review' starting 2026-10-01T15:00:00Z with attendees "
                "Ana (ana@example.com) and Bo (bo@example.com), located in Berlin, room 4.12."
            ),
        ),
        tools=(_CREATE_EVENT,),
        expect=ProbeExpectation(
            tool_names=("create_event",),
            exact_calls=True,
            required_argument_keys={"create_event": ("title", "attendees", "location")},
        ),
    ),
    Scenario(
        id="unicode-args",
        description="Non-ASCII text in the arguments: 東京 and 🚀 must survive unchanged.",
        messages=(
            _user("Save a note titled 'Grüße aus Zürich' whose body is exactly: Café ☕ in 東京 — naïve résumé 🚀"),
        ),
        tools=(_SAVE_NOTE,),
        expect=ProbeExpectation(
            tool_names=("save_note",),
            exact_calls=True,
            required_argument_keys={"save_note": ("title", "body")},
            argument_contains=("東京", "🚀"),
        ),
    ),
    Scenario(
        id="empty-args",
        description="A tool without parameters: arguments must still be a JSON object ('{}'), not ''.",
        messages=(_user("What time is it on the server? Use the tool."),),
        tools=(_SERVER_TIME,),
        expect=ProbeExpectation(tool_names=("get_server_time",), exact_calls=True),
    ),
    Scenario(
        id="forced-tool-choice",
        description="tool_choice names a function; the server must return a call to it.",
        messages=(_user("Tell me something about Lisbon."),),
        tools=(_WEATHER, _SAVE_NOTE),
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        expect=_weather_expectation("Lisbon"),
    ),
    Scenario(
        id="tool-result-followup",
        description="After a tool result the model answers in content without calling again.",
        messages=(
            _user("What's the weather in Paris?"),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_probe_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_probe_1", "content": '{"temp_c": 18, "sky": "clear"}'},
        ),
        tools=(_WEATHER,),
        expect=ProbeExpectation(expect_content=True),
    ),
    Scenario(
        id="call-id-roundtrip",
        description=(
            "Two requests: the server's call IDs must be present and unique, and scripted results sent back "
            "under those IDs must get a content answer."
        ),
        messages=(
            _user(
                "What's the weather in Paris and in Tokyo right now? Call get_weather once per city, "
                "both calls in this single turn, then answer from the results."
            ),
        ),
        tools=(_WEATHER,),
        expect=_weather_expectation("Paris", "Tokyo"),
        extra_body={"parallel_tool_calls": True},
        followup_results={
            "paris": '{"temp_c": 18, "sky": "clear"}',
            "tokyo": '{"temp_c": 24, "sky": "light rain"}',
        },
    ),
    Scenario(
        id="reasoning-then-call",
        description=(
            "Reasoning (if the model has it) must arrive in reasoning_content, never as tags in content, "
            "followed by a call."
        ),
        messages=(
            _user(
                "Think it through step by step: which number is larger, 9.11 or 9.9? "
                "Then record the larger number with the record_answer tool."
            ),
        ),
        tools=(_RECORD_ANSWER,),
        expect=ProbeExpectation(
            tool_names=("record_answer",), exact_calls=True, required_argument_keys={"record_answer": ("answer",)}
        ),
    ),
)
"""The default scenario set."""


# --------------------------------------------------------------------------- HTTP


class ProbeRequestError(Exception):
    """The request failed (transport, HTTP status, or an unreadable response)."""


class MalformedReply(ProbeRequestError):
    """A reply arrived, but a field has the wrong JSON type, so it cannot be read. Names the field, never its value."""


_T = TypeVar("_T", dict[str, Any], list[Any], str)
_JSON_NAMES: Mapping[type, str] = {dict: "an object", list: "a list", str: "a string"}


def _require(value: Any, kind: type[_T], what: str) -> _T:
    if not isinstance(value, kind):
        raise MalformedReply(f"{what} is {type(value).__name__}, not {_JSON_NAMES[kind]}")
    return value


def _optional(value: Any, kind: type[_T], what: str) -> _T:
    """Like :func:`_require`, but ``null`` or a missing field is an empty value."""
    return kind() if value is None else _require(value, kind, what)


@dataclass(frozen=True)
class ChatResponse:
    """One /chat/completions exchange, accumulated into a :class:`ParseResult`."""

    result: ParseResult
    latency_s: float
    finish_reason: str | None = None
    problems: tuple[str, ...] = ()
    """OpenAI-protocol violations that break clients (fail the scenario)."""
    warnings: tuple[str, ...] = ()
    """Protocol oddities some clients tolerate (reported, do not fail)."""
    call_ids: tuple[str | None, ...] = ()
    """Per tool call, the ``id`` (chat) or ``call_id`` (Responses) the server returned; ``None`` if missing."""


def _endpoint(base_url: str, api: Api = "chat") -> str:
    return base_url.rstrip("/") + API_PATHS[api]


def check_base_url(url: str) -> str:
    """Validate ``--base-url``: an ``http(s)://host[:port]/path`` URL without
    userinfo, query or fragment. Returns it unchanged; raises ``ValueError``.
    """
    try:
        p = urllib.parse.urlsplit(url)
        port = p.port  # raises ValueError for a bad port
    except ValueError as e:
        raise ValueError(f"invalid URL {url!r}: {e}") from None
    if port == 0:
        raise ValueError("base URL port must not be 0")
    if p.scheme not in ("http", "https"):
        raise ValueError(f"base URL must start with http:// or https:// (got {safe_url(url) or url!r})")
    if not p.hostname:
        raise ValueError("base URL has no host")
    if p.username is not None or p.password is not None:
        raise ValueError("base URL must not contain user:password@; pass the key with --api-key-env")
    if p.query or p.fragment:
        raise ValueError("base URL must not contain a query or fragment")
    check_url_path(url)
    return url


_CONTROL = re.compile(r"[\x00-\x20\x7f-\x9f]")
_UNRESERVED = r"A-Za-z0-9._~\-"
_SAFE_PATH = re.compile(
    rf"(?:[{_UNRESERVED}/]|%(?:2[de]|3[0-9]|4[1-9a-f]|5[0-9af]|6[1-9a-f]|7[0-9ae]))*", re.IGNORECASE
)
"""Path characters allowed in a base URL: unreserved characters, '/', and ``%XX`` escapes that decode to
unreserved characters only (so '%' itself, i.e. double encoding, is never accepted)."""


def check_url_path(url: str) -> None:
    """Reject URLs whose path could be read differently by the allowlist and by the server.

    Refused: control characters or spaces anywhere, backslashes, encoded slashes, backslashes and NULs
    (``%2f``, ``%5c``, ``%00``, any case), and ``.`` / ``..`` segments, raw or percent-encoded (``%2e``),
    even double-encoded. ``;`` is refused, and so is any character outside ``[A-Za-z0-9._~-/]`` other than
    ``%XX`` escapes of unreserved characters. Raises ``ValueError``.
    """
    if _CONTROL.search(url) or "\\" in url:
        raise ValueError("base URL must not contain control characters, spaces or backslashes")
    path = urllib.parse.urlsplit(url).path
    if re.search(r"%(?:2f|5c|00)", path, re.IGNORECASE):
        raise ValueError("base URL path must not contain encoded slashes, backslashes or NULs")
    if ";" in path:
        raise ValueError("base URL path must not contain ';' (matrix parameters)")
    if not _SAFE_PATH.fullmatch(path):
        raise ValueError("base URL path may only contain letters, digits, '._~-/' and %XX escapes of those")
    for segment in path.split("/"):
        if urllib.parse.unquote(segment) in (".", ".."):
            raise ValueError("base URL path must not contain '.' or '..' segments")


def is_loopback(url: str) -> bool:
    """True if ``url``'s host is ``localhost`` or a loopback IP address."""
    host = (urllib.parse.urlsplit(url).hostname or "").rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_this_machine(url: str) -> bool:
    """:func:`is_loopback`, or the unspecified address (``0.0.0.0``, ``::``) that servers print at startup."""
    try:
        return ipaddress.ip_address(urllib.parse.urlsplit(url).hostname or "").is_unspecified or is_loopback(url)
    except ValueError:
        return is_loopback(url)


def check_api_key(key: str | None) -> None:
    """Raise ``ValueError``, without quoting the key, if it has characters no bearer token can have."""
    if key and not re.fullmatch(r"[\x20-\x7e]+", key):
        raise ValueError("the API key contains a line break, a control character or a non-ASCII character")


def insecure_key_transport(url: str) -> bool:
    """True if a key sent to ``url`` would cross the network in cleartext (http, not loopback)."""
    return urllib.parse.urlsplit(url).scheme == "http" and not is_loopback(url)


def check_reachable(base_url: str, timeout_s: float = 10.0) -> None:
    """Open (and close) a TCP connection to the endpoint's host; sends nothing.

    Raises :class:`ProbeRequestError` with one readable line if it cannot connect.
    """
    p = urllib.parse.urlsplit(base_url)
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        with socket.create_connection((p.hostname or "", port), timeout=timeout_s):
            pass
    except OSError as e:
        raise ProbeRequestError(f"cannot reach {safe_url(base_url)}: {e.strerror or e}") from None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib's default handler resends ``Authorization`` to any host."""

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        raise ProbeRequestError(
            f"HTTP {code} redirect to {safe_url(newurl)} not followed (point --base-url at the final URL)"
        )


_OPENER = urllib.request.build_opener(_NoRedirect)
_LOOPBACK_OPENER = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))
"""Ignores ``http_proxy``: a request to this machine, and its key, must not leave through a proxy."""

ConnectFn = Callable[..., socket.socket]
"""``socket.create_connection``-compatible: ``(address, timeout, source_address) -> socket``."""


def guarded_opener(connect: ConnectFn) -> urllib.request.OpenerDirector:
    """An opener that makes every TCP connection through ``connect`` instead of ``socket.create_connection``.

    ``connect`` resolves and vets the address and connects to the vetted IP itself, so there is no gap between
    the check and the connection (no DNS-rebinding window). Redirects are refused and environment proxies are
    ignored (a proxy would connect on the caller's behalf, past the vetting). TLS still verifies the hostname.
    """

    def watched_connect(address: tuple[str, int], timeout: Any = None, source_address: Any = None) -> socket.socket:
        dog = _WATCHDOG.get()
        if dog is None:
            return connect(address, timeout, source_address)
        # The connect (and the TLS handshake after it) may take at most the time left to the deadline.
        left = dog.remaining()
        sock = connect(address, left if timeout is None else min(timeout, left), source_address)
        dog.register(sock)
        return sock

    class _Http(http.client.HTTPConnection):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = watched_connect

        def connect(self) -> None:
            super().connect()
            if (dog := _WATCHDOG.get()) is not None and self.sock is not None:
                dog.register(self.sock)

    class _Https(http.client.HTTPSConnection):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = watched_connect

        def connect(self) -> None:
            super().connect()
            if (dog := _WATCHDOG.get()) is not None and self.sock is not None:
                dog.register(self.sock)  # the TLS socket replaces the raw one

    class _HttpHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
            return self.do_open(_Http, req)

    class _HttpsHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
            return self.do_open(_Https, req, context=getattr(self, "_context", None))

    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _HttpHandler, _HttpsHandler)


def safe_url(url: str) -> str:
    """``url`` without userinfo, query or fragment (they may carry credentials)."""
    p = urllib.parse.urlsplit(url)
    host = p.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = host + (f":{p.port}" if p.port else "")
    return urllib.parse.urlunsplit((p.scheme, netloc, p.path, "", ""))


_MIN_REDACT = 8
"""Shorter keys are not redacted: replacing a 1-3 character string mangles messages."""


def _redact(text: str, secret: str | None) -> str:
    if not secret or len(secret) < _MIN_REDACT:
        return text
    for form in key_forms(secret):
        text = text.replace(form, "***")
    return text


_MIN_PREFIX = 4


def _clip_redacted(raw: bytes, n: int, secret: str | None) -> str:
    """Redact the whole of ``raw`` (which may extend past ``n`` by the longest key form), then keep ``n`` bytes.

    Redacting before truncating means a key straddling byte ``n`` is replaced whole; any trailing run that is
    still a prefix (>= 4 chars) of a key form is dropped as well.
    """
    text = _redact(raw.decode("utf-8", "replace"), secret)
    text = text.encode("utf-8")[:n].decode("utf-8", "ignore")
    if secret and len(secret) >= _MIN_REDACT:
        forms = key_forms(secret)
        cut = True
        while cut:
            cut = False
            for form in forms:
                for k in range(min(len(form) - 1, len(text)), _MIN_PREFIX - 1, -1):
                    if text.endswith(form[:k]):
                        text, cut = text[:-k], True
                        break
    return text


class _Accumulator:
    """OpenAI-client-style stream accumulation (content/reasoning concatenated,
    tool-call deltas merged by ``index``: name set once, arguments concatenated)."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.problems: list[str] = []
        self.warnings: list[str] = []

    def _note(self, bucket: list[str], msg: str) -> None:
        if msg not in bucket:
            bucket.append(msg)

    def add_chunk(self, chunk: Any) -> None:
        chunk = _require(chunk, dict, "stream chunk")
        if error := chunk.get("error") or (chunk if chunk.get("object") == "error" else None):
            raise ProbeRequestError(f"error event in stream: {json.dumps(error, ensure_ascii=False)[:300]}")
        for choice in _optional(chunk.get("choices"), list, "choices"):
            if _require(choice, dict, "choice").get("index", 0) != 0:
                continue
            content, reasoning, calls = _message_fields(_optional(choice.get("delta"), dict, "delta"))
            self.content.append(content)
            self.reasoning.append(reasoning)
            for tc in calls:
                self._add_tool_delta(_require(tc, dict, "tool-call delta"))
            if reason := _optional(choice.get("finish_reason"), str, "finish_reason"):
                self.finish_reason = reason

    def _add_tool_delta(self, tc: Mapping[str, Any]) -> None:
        idx = tc.get("index")
        if type(idx) is not int or idx < 0:
            if type(idx) is int:
                self._note(self.problems, f"tool-call delta has the negative index {idx}")
            else:
                self._note(self.problems, "tool-call delta without an integer 'index' (clients cannot merge deltas)")
            last = max(self.calls, default=None)
            if last is None or (tc.get("id") is not None and tc.get("id") != self.calls[last]["id"]):
                idx = len(self.calls)
            else:
                idx = last
        slot = self.calls.setdefault(idx, {"id": None, "name": None, "args": []})
        if call_id := _optional(tc.get("id"), str, f"tool call {idx}: id"):
            if slot["id"] is not None and slot["id"] != call_id:
                self._note(self.warnings, f"tool call {idx}: id changed mid-stream")
            slot["id"] = slot["id"] or call_id
        fn = _optional(tc.get("function"), dict, f"tool call {idx}: function")
        name = _optional(fn.get("name"), str, f"tool call {idx}: function name")
        if name:
            if slot["name"] is None:
                slot["name"] = name
            elif name == slot["name"]:
                self._note(
                    self.warnings,
                    f"tool call {idx}: name repeated in a later delta "
                    "(clients that concatenate name fragments see a doubled name)",
                )
            else:
                self._note(self.problems, f"tool call {idx}: conflicting names {slot['name']!r} / {name!r}")
        args = fn.get("arguments")
        if isinstance(args, str):
            slot["args"].append(args)
        elif args is not None:
            self._note(self.problems, f"tool call {idx}: arguments delta is {type(args).__name__}, not a string")
            slot["args"].append(json.dumps(args, ensure_ascii=False))

    def finish(self, latency_s: float) -> ChatResponse:
        calls: list[ParsedToolCall] = []
        for idx in sorted(self.calls):
            slot = self.calls[idx]
            if slot["name"] is None:
                self._note(self.problems, f"tool call {idx}: no function name in any delta")
            if slot["id"] is None:
                self._note(self.warnings, f"tool call {idx}: no id (needed to send the tool result back)")
            calls.append(ParsedToolCall(slot["name"] or "", "".join(slot["args"])))
        _check_finish_reason(self.finish_reason, bool(calls), self.warnings)
        return ChatResponse(
            result=ParseResult(
                content="".join(self.content) or None,
                reasoning_content="".join(self.reasoning) or None,
                tool_calls=tuple(calls),
            ),
            latency_s=latency_s,
            finish_reason=self.finish_reason,
            problems=tuple(self.problems),
            warnings=tuple(self.warnings),
            call_ids=tuple(self.calls[idx]["id"] or None for idx in sorted(self.calls)),
        )


def _message_fields(msg: Mapping[str, Any]) -> tuple[str, str, list[Any]]:
    """Content, reasoning (from either field name) and tool calls of a chat message or delta."""
    content = _optional(msg.get("content"), str, "content")
    reasoning = _optional(msg.get("reasoning_content"), str, "reasoning_content")
    reasoning = reasoning or _optional(msg.get("reasoning"), str, "reasoning")
    return content, reasoning, _optional(msg.get("tool_calls"), list, "tool_calls")


_FINISHED = frozenset({"stop", "eos", "tool_calls", "function_call"})
CUT_OFF_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "model_length",
        "abort",
        "cancelled",
        "content_filter",
        "error",
        "repetition",
        "server_interrupted",
        "timeout",
    }
)
"""Chat ``finish_reason`` values of a reply that the model did not finish."""
_UNFINISHED_STATUSES = frozenset({"incomplete", "failed", "cancelled", "in_progress", "queued"})
"""The same for the Responses ``status``: every status in OpenAI's reference except ``completed``."""


def _check_finish_reason(reason: str | None, has_calls: bool, warnings: list[str]) -> None:
    if has_calls and reason != "tool_calls":
        warnings.append(f"finish_reason is {reason!r} although tool calls were returned (OpenAI sends 'tool_calls')")
    elif reason not in _FINISHED | CUT_OFF_REASONS:
        warnings.append(f"finish_reason is {reason!r}, which does not say whether the reply is complete")


def _check_status(status: str | None, warnings: list[str]) -> None:
    if status != "completed" and status not in _UNFINISHED_STATUSES:
        warnings.append(f"response status is {status!r}, not 'completed'")


def iter_sse_data(lines: Iterable[bytes]) -> Iterator[str]:
    """Yield the ``data`` payload of each server-sent event (multi-line data joined by ``\\n``)."""
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if name == "data":
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


def _parse_message(payload: Any, latency_s: float) -> ChatResponse:
    payload = _require(payload, dict, "reply body")
    if payload.get("error") and not payload.get("choices"):
        raise ProbeRequestError(f"error response: {json.dumps(payload['error'], ensure_ascii=False)[:300]}")
    choices = _optional(payload.get("choices"), list, "choices")
    if not choices:
        raise ProbeRequestError("response has no choices")
    choice = _require(choices[0], dict, "choice")
    content, reasoning, tool_calls = _message_fields(_optional(choice.get("message"), dict, "message"))
    problems: list[str] = []
    warnings: list[str] = []
    calls: list[ParsedToolCall] = []
    ids: list[str | None] = []
    for i, tc in enumerate(tool_calls):
        fn = _optional(_require(tc, dict, f"tool call {i}").get("function"), dict, f"tool call {i}: function")
        name = _optional(fn.get("name"), str, f"tool call {i}: function name")
        ids.append(_optional(tc.get("id"), str, f"tool call {i}: id") or None)
        args = fn.get("arguments")
        if not isinstance(args, str):
            problems.append(f"tool call {i}: arguments is {type(args).__name__}, not a JSON string")
            args = "" if args is None else json.dumps(args, ensure_ascii=False)
        if ids[i] is None:
            warnings.append(f"tool call {i}: no id (needed to send the tool result back)")
        if not name:
            problems.append(f"tool call {i}: no function name")
        calls.append(ParsedToolCall(name, args))
    reason = _optional(choice.get("finish_reason"), str, "finish_reason") or None
    _check_finish_reason(reason, bool(calls), warnings)
    return ChatResponse(
        result=ParseResult(content=content or None, reasoning_content=reasoning or None, tool_calls=tuple(calls)),
        latency_s=latency_s,
        finish_reason=reason,
        problems=tuple(problems),
        warnings=tuple(warnings),
        call_ids=tuple(ids),
    )


@dataclass(frozen=True)
class ResponseLimits:
    """Optional caps on one response (by default :func:`probe` sets only ``deadline_s``; the MCP server sets all)."""

    max_bytes: int | None = None
    """Total bytes read from the body (JSON body, or all SSE lines)."""
    deadline_s: float | None = None
    """Wall-clock budget for the whole request, however slowly the server drips bytes."""
    error_bytes: int = 300
    """Bytes of an HTTP error body kept in the error message."""
    error_reason: bool = True
    """Keep the HTTP reason phrase, which the server chooses, in the error message."""
    ends_at: float | None = None
    """``time.monotonic()`` time after which no request may still run (an overall cap on a whole probe)."""
    cancelled: threading.Event | None = None
    """Once set, no new request starts (requests already running still end by their deadline)."""

    def for_request(self) -> ResponseLimits:
        """These limits for a request starting now: ``deadline_s`` shortened to the time left before ``ends_at``."""
        if self.cancelled is not None and self.cancelled.is_set():
            raise ProbeRequestError("probe call was cancelled")
        if self.ends_at is None:
            return self
        left = self.ends_at - time.monotonic()
        if left <= 0:
            raise ProbeRequestError("probe exceeded its overall time limit")
        return replace(self, deadline_s=left if self.deadline_s is None else min(self.deadline_s, left), ends_at=None)


class _Budget:
    def __init__(self, limits: ResponseLimits | None) -> None:
        self.limit = limits.max_bytes if limits else None
        self.deadline = time.monotonic() + limits.deadline_s if limits and limits.deadline_s else None
        self.used = 0

    def spend(self, n: int) -> None:
        self.used += n
        if self.limit is not None and self.used > self.limit:
            raise ProbeRequestError(f"response larger than {self.limit} bytes")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise ProbeRequestError("request exceeded its overall deadline")

    def lines(self, resp: Any) -> Iterator[bytes]:
        """Lines of the body; reads whatever has arrived (``read1``) so the deadline is checked on every packet."""
        buf = b""
        while chunk := resp.read1(8192):
            self.spend(len(chunk))
            buf += chunk
            *done, buf = buf.split(b"\n")
            for line in done:
                yield line + b"\n"
        if buf:
            yield buf

    def read_all(self, resp: Any) -> bytes:
        parts: list[bytes] = []
        while chunk := resp.read1(65536):
            self.spend(len(chunk))
            parts.append(chunk)
        return b"".join(parts)


class _Watchdog:
    """Shuts down the request's sockets when the wall-clock deadline passes, so a blocked connect, header
    read, body read or error-body read ends at the deadline however slowly the server drips bytes."""

    def __init__(self, seconds: float) -> None:
        self.deadline = time.monotonic() + seconds
        self.fired = False
        self._socks: list[socket.socket] = []
        self._lock = threading.Lock()
        self._timer = threading.Timer(seconds, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def remaining(self) -> float:
        if self.fired:
            raise TimeoutError("request exceeded its overall deadline")
        return max(self.deadline - time.monotonic(), 0.001)

    def register(self, sock: socket.socket) -> None:
        with self._lock:
            self._socks.append(sock)
            fired = self.fired
        if fired:
            self._kill(sock)

    @staticmethod
    def _kill(sock: socket.socket) -> None:
        with contextlib.suppress(OSError, ValueError):
            sock.shutdown(socket.SHUT_RDWR)

    def _fire(self) -> None:
        with self._lock:
            self.fired = True
            socks = list(self._socks)
        for sock in socks:
            self._kill(sock)

    def cancel(self) -> None:
        self._timer.cancel()


_WATCHDOG: contextvars.ContextVar[_Watchdog | None] = contextvars.ContextVar("canitoolcall_watchdog", default=None)


class _ResponsesAccumulator(_Accumulator):
    """Responses API stream accumulation, the way the OpenAI SDK builds its
    snapshot: output items announced by ``response.output_item.added`` and
    keyed by ``output_index``, text, reasoning and argument deltas appended.
    The ``*.done`` events, ``response.output_item.done`` items and the
    ``response.completed`` output are then checked against the deltas."""

    def __init__(self) -> None:
        super().__init__()
        self.summary: list[str] = []
        self.done_items: dict[int, Mapping[str, Any]] = {}
        self.final: Mapping[str, Any] | None = None

    def add_chunk(self, chunk: Any) -> None:
        kind = _require(chunk, dict, "stream event").get("type")
        if kind in ("error", "response.failed"):
            detail = chunk
            if kind == "response.failed":
                detail = _optional(chunk.get("response"), dict, f"{kind} response").get("error")
            raise ProbeRequestError(f"{kind} event in stream: {json.dumps(detail, ensure_ascii=False)[:300]}")
        idx = chunk.get("output_index")
        if type(idx) is not int or idx < 0:
            if "output_index" in chunk or str(kind).startswith(("response.output_item.", "response.function_call")):
                self._note(self.problems, f"{kind} event without an integer 'output_index'")
            idx = -1
        if kind == "response.output_item.added" and idx >= 0:
            item = _optional(chunk.get("item"), dict, f"{kind} item")
            if item.get("type") == "function_call":
                self.calls[idx] = {
                    "id": _optional(item.get("call_id"), str, f"{kind} call_id"),
                    "name": _optional(item.get("name"), str, f"{kind} function name"),
                    "args": [_optional(item.get("arguments"), str, f"{kind} arguments")],
                }
        elif kind == "response.function_call_arguments.delta" and idx >= 0:
            if idx not in self.calls:
                self._note(self.problems, f"arguments delta for output {idx} before its function_call item was added")
                self.calls[idx] = {"id": None, "name": None, "args": []}
            delta = chunk.get("delta")
            if not isinstance(delta, str):
                self._note(self.problems, f"output {idx}: arguments delta is {type(delta).__name__}, not a string")
            self.calls[idx]["args"].append(delta if isinstance(delta, str) else json.dumps(delta, ensure_ascii=False))
        elif kind == "response.function_call_arguments.done" and idx in self.calls:
            self.calls[idx]["done"] = chunk.get("arguments")
        elif kind == "response.output_text.delta":
            self.content.append(_optional(chunk.get("delta"), str, f"{kind} delta"))
        elif kind == "response.reasoning_text.delta":
            self.reasoning.append(_optional(chunk.get("delta"), str, f"{kind} delta"))
        elif kind == "response.reasoning_summary_text.delta":
            self.summary.append(_optional(chunk.get("delta"), str, f"{kind} delta"))
        elif kind == "response.output_item.done" and idx >= 0:
            self.done_items[idx] = _optional(chunk.get("item"), dict, f"{kind} item")
        elif kind in ("response.completed", "response.incomplete"):
            self.final = _optional(chunk.get("response"), dict, f"{kind} response")
            if kind == "response.incomplete":
                self.final = {**self.final, "status": "incomplete"}
                self._note(self.warnings, f"response.incomplete: {self.final.get('incomplete_details')}")

    def finish(self, latency_s: float) -> ChatResponse:
        calls: list[ParsedToolCall] = []
        for i, idx in enumerate(sorted(self.calls)):
            slot = self.calls[idx]
            args = "".join(slot["args"])
            if not slot["name"]:
                self._note(self.problems, f"tool call {i}: no function name in its function_call item")
            if not slot["id"]:
                self._note(self.problems, f"tool call {i}: no call_id (function_call_output cannot refer to it)")
            if "done" not in slot:
                self._note(self.warnings, f"tool call {i}: no response.function_call_arguments.done event")
            elif slot["done"] != args:
                self._note(
                    self.problems,
                    f"tool call {i}: response.function_call_arguments.done differs from the accumulated deltas",
                )
            calls.append(ParsedToolCall(slot["name"] or "", args))
        streamed = [(c.name, c.arguments_raw) for c in calls]
        if self.final is None:
            self._note(self.problems, "stream ended without response.completed (the OpenAI SDK raises on that)")

        content = "".join(self.content)
        reasoning = "".join(self.reasoning) or "".join(self.summary)

        def calls_in(items: Sequence[Any], where: str) -> list[tuple[str, str | None]]:
            text, thought, found = _read_output(items, [])
            # The deltas are judged with the rest of the reply. Text that only the final events carry is judged here.
            if text and text != content:
                for leak in _find_leaks(where, [text], LEAK_MARKERS):
                    self._note(self.problems, leak)
            if thought and thought != reasoning:
                for leak in _find_leaks(f"the reasoning in {where}", [thought], REASONING_DELIMITERS):
                    self._note(self.problems, leak)
            return [(c.name, c.arguments_raw) for c in found]

        item_done = calls_in([self.done_items[k] for k in sorted(self.done_items)], "response.output_item.done")
        if streamed and not item_done:
            self._note(self.warnings, "no response.output_item.done event for the function_call items")
        elif item_done != streamed:
            self._note(self.problems, f"response.output_item.done items have calls {item_done}, the deltas {streamed}")
        output = _optional((self.final or {}).get("output"), list, "response.completed output")
        if output and (final := calls_in(output, "the response.completed output")) != streamed:
            self._note(self.problems, f"response.completed output has calls {final}, the deltas {streamed}")
        status = _optional((self.final or {}).get("status"), str, "response status") or None
        if self.final is not None:
            _check_status(status, self.warnings)
        return ChatResponse(
            result=ParseResult(content=content or None, reasoning_content=reasoning or None, tool_calls=tuple(calls)),
            latency_s=latency_s,
            finish_reason=status,
            problems=tuple(self.problems),
            warnings=tuple(self.warnings),
            call_ids=tuple(self.calls[idx]["id"] or None for idx in sorted(self.calls)),
        )


def _part_texts(item: Mapping[str, Any], key: str, kind: str) -> list[str]:
    """The texts of the ``kind`` parts in an output item's ``key`` list."""
    parts = [_require(p, dict, f"{key} part") for p in _optional(item.get(key), list, f"output item {key}")]
    return [_optional(p.get("text"), str, f"{kind} text") for p in parts if p.get("type") == kind]


def _read_output(items: Sequence[Any], problems: list[str]) -> tuple[str | None, str | None, list[ParsedToolCall]]:
    """Content, reasoning and calls from Responses API output items."""
    content: list[str] = []
    reasoning: list[str] = []
    summary: list[str] = []
    calls: list[ParsedToolCall] = []
    for item in items:
        kind = _require(item, dict, "output item").get("type")
        if kind == "message":
            content += _part_texts(item, "content", "output_text")
        elif kind == "reasoning":
            reasoning += _part_texts(item, "content", "reasoning_text")
            summary += _part_texts(item, "summary", "summary_text")
        elif kind == "function_call":
            i = len(calls)
            name = _optional(item.get("name"), str, f"tool call {i}: function name")
            args = item.get("arguments")
            if not isinstance(args, str):
                problems.append(f"tool call {i}: arguments is {type(args).__name__}, not a JSON string")
                args = "" if args is None else json.dumps(args, ensure_ascii=False)
            if not _optional(item.get("call_id"), str, f"tool call {i}: call_id"):
                problems.append(f"tool call {i}: no call_id (function_call_output cannot refer to it)")
            if not name:
                problems.append(f"tool call {i}: no function name")
            calls.append(ParsedToolCall(name, args))
    return "".join(content) or None, "".join(reasoning) or "".join(summary) or None, calls


def _parse_response(payload: Any, latency_s: float) -> ChatResponse:
    payload = _require(payload, dict, "reply body")
    if payload.get("error") and not payload.get("output"):
        raise ProbeRequestError(f"error response: {json.dumps(payload['error'], ensure_ascii=False)[:300]}")
    output = payload.get("output")
    if not isinstance(output, list):
        raise ProbeRequestError("response has no output list")
    problems: list[str] = []
    content, reasoning, calls = _read_output(output, problems)
    status = _optional(payload.get("status"), str, "response status") or None
    warnings: list[str] = []
    _check_status(status, warnings)
    return ChatResponse(
        result=ParseResult(content=content, reasoning_content=reasoning, tool_calls=tuple(calls)),
        latency_s=latency_s,
        finish_reason=status,
        problems=tuple(problems),
        warnings=tuple(warnings),
        call_ids=tuple(i.get("call_id") or None for i in output if i.get("type") == "function_call"),
    )


def chat_response(
    base_url: str,
    model: str,
    scenario: Scenario,
    *,
    stream: bool,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    api: Api = "chat",
    opener: urllib.request.OpenerDirector | None = None,
    limits: ResponseLimits | None = None,
) -> ChatResponse:
    """One /chat/completions (or ``api="responses"``: /responses) request with protocol diagnostics.

    Raises :class:`ProbeRequestError` on transport/HTTP failures and :class:`MalformedReply` for a reply that
    cannot be read; the message never contains ``api_key`` (keys under 8 characters are not filtered). Raises
    ``ValueError`` for a key that :func:`check_api_key` refuses.

    With ``limits.deadline_s`` the deadline covers everything from connect to the last byte (error bodies
    included) for openers made by :func:`guarded_opener`. For other openers it is checked whenever part of the
    body arrives, so a server that goes silent can add one more ``timeout_s``.
    """
    check_api_key(api_key)
    limits = limits.for_request() if limits else None
    dog = _Watchdog(limits.deadline_s) if limits and limits.deadline_s and opener is not None else None
    token = _WATCHDOG.set(dog)
    try:
        out = _chat_response(base_url, model, scenario, stream, api_key, timeout_s, opener, limits, api)
    except ProbeRequestError as e:
        if dog is not None and dog.fired:
            raise ProbeRequestError("request exceeded its overall deadline") from None
        message = _redact(str(e), api_key)
        if api_key and len(api_key) >= _MIN_REDACT:
            message = _drop_key_tail(message, key_forms(api_key))  # a cut can leave the start of an echoed key
        raise type(e)(message) from None
    finally:
        _WATCHDOG.reset(token)
        if dog is not None:
            dog.cancel()
    if dog is not None and dog.fired:  # sockets were cut mid-body: the response may be partial
        raise ProbeRequestError("request exceeded its overall deadline")
    return out


def _load_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as e:
        raise ProbeRequestError(f"unreadable response: {e}") from None


def _chat_response(
    base_url: str,
    model: str,
    scenario: Scenario,
    stream: bool,
    api_key: str | None,
    timeout_s: float,
    opener: urllib.request.OpenerDirector | None,
    limits: ResponseLimits | None,
    api: Api,
) -> ChatResponse:
    acc_type, parse = (_ResponsesAccumulator, _parse_response) if api == "responses" else (_Accumulator, _parse_message)
    body = json.dumps(scenario.request_body(model, stream=stream, api=api), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    budget = _Budget(limits)
    try:
        req = urllib.request.Request(_endpoint(base_url, api), data=body, headers=headers, method="POST")
        default = _LOOPBACK_OPENER if _is_this_machine(base_url) else _OPENER
        with (opener or default).open(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if stream and "text/event-stream" in ctype:
                acc = acc_type()
                for data in iter_sse_data(budget.lines(resp)):
                    if data.strip() == "[DONE]":
                        break
                    acc.add_chunk(_load_json(data))
                else:
                    if api == "chat" and acc.finish_reason is None:
                        acc.problems.append("stream ended without a finish_reason or [DONE]: the reply was cut off")
                return acc.finish(time.monotonic() - t0)
            payload = _load_json(budget.read_all(resp).decode("utf-8"))
            out = parse(payload, time.monotonic() - t0)
            if stream:
                note = f"stream=true was ignored (Content-Type {ctype or 'missing'!r}, not text/event-stream)"
                return replace(out, problems=(*out.problems, note))
            return out
    except urllib.error.HTTPError as e:
        n = limits.error_bytes if limits else 300
        extra = max((len(f.encode("utf-8")) for f in key_forms(api_key)), default=0) if api_key else 0
        raw = b""
        with contextlib.suppress(OSError, http.client.HTTPException):  # the body may stall or be cut; the status stands
            raw = e.read(n + extra) if e.fp is not None else b""
        snippet = _clip_redacted(raw, n, api_key)
        reason = f" {e.reason}" if limits is None or limits.error_reason else ""
        raise ProbeRequestError(_redact(f"HTTP {e.code}{reason}: {snippet}".strip(), api_key)) from None
    except ProbeRequestError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProbeRequestError(_redact(f"request failed: {e}", api_key)) from None
    except UnicodeDecodeError as e:
        raise ProbeRequestError(f"unreadable response: {e}") from None
    except http.client.HTTPException as e:  # InvalidURL, BadStatusLine, LineTooLong, IncompleteRead ...
        raise ProbeRequestError(_redact(f"invalid HTTP exchange: {type(e).__name__}", api_key)) from None
    except ValueError as e:  # e.g. "unknown url type" from Request()
        raise ProbeRequestError(_redact(f"invalid request URL: {e}", api_key)) from None


def chat(
    base_url: str, model: str, scenario: Scenario, *, stream: bool, api_key: str | None = None, timeout_s: float = 60.0
) -> tuple[ParseResult, float]:
    """One /chat/completions request; returns the accumulated parse and latency.

    Streaming responses are accumulated OpenAI-client style (content and
    reasoning deltas concatenated; tool-call deltas merged by index).
    """
    r = chat_response(base_url, model, scenario, stream=stream, api_key=api_key, timeout_s=timeout_s)
    return r.result, r.latency_s


# --------------------------------------------------------------------------- judging


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _found_markers(texts: Iterable[str], markers: Sequence[str]) -> list[str]:
    return sorted({m for t in texts for m in markers if m in t})


def _find_leaks(field_name: str, texts: Iterable[str], markers: Sequence[str]) -> list[str]:
    return [f"marker {m!r} leaked into {field_name}" for m in _found_markers(texts, markers)]


def _has_blank(value: Any, schema: Any) -> bool:
    """True for a blank string, an empty list or object, or one that contains any under a key ``schema`` declares."""
    schema = schema if isinstance(schema, dict) else {}  # JSON Schema also allows true and false
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list):
        return not value or any(_has_blank(v, schema.get("items") or {}) for v in value)
    if isinstance(value, dict):
        declared = schema.get("properties") or {}
        return not value or any(_has_blank(v, declared[k]) for k, v in value.items() if k in declared)
    return False


def _is_subsequence(needle: Sequence[str], hay: Sequence[str]) -> bool:
    it = iter(hay)
    return all(any(n == h for h in it) for n in needle)


def evaluate(
    scenario: Scenario,
    result: ParseResult,
    *,
    markers: Sequence[str] = LEAK_MARKERS,
    reasoning_delimiters: Sequence[str] = REASONING_DELIMITERS,
) -> tuple[ProbeStatus, str | None]:
    """Judge one observed result against ``scenario.expect``.

    Same as :func:`evaluate_with_warnings` without the warnings.
    """
    status, detail, _ = evaluate_with_warnings(
        scenario, result, markers=markers, reasoning_delimiters=reasoning_delimiters
    )
    return status, detail


def evaluate_with_warnings(
    scenario: Scenario,
    result: ParseResult,
    *,
    markers: Sequence[str] = LEAK_MARKERS,
    reasoning_delimiters: Sequence[str] = REASONING_DELIMITERS,
    show_argument_values: bool = True,
) -> tuple[ProbeStatus, str | None, tuple[str, ...]]:
    """Judge one observed result against ``scenario.expect``; returns
    ``(status, detail, warnings)``.

    Always checked: every call names an offered tool, its arguments decode to
    a JSON object valid against the tool's ``parameters`` schema, no format
    marker leaks into content, tool names or argument values, and no U+FFFD
    replacement character appears. Then the scenario's expectation.

    In ``reasoning_content``, ``reasoning_delimiters`` (``<think>``, Harmony
    channel markup, ...) fail: the reasoning parser must strip them. Other
    markers (tool-call markup) do not fail on their own: the expected reasoning
    is unknown and models often draft their call while thinking. They are
    returned as a warning, and added as a hint to the detail when the expected
    calls are missing or wrong (the call may be stuck in the reasoning).
    """
    if result.exception:
        return "fail", f"exception: {result.exception}", ()
    exp = scenario.expect
    problems: list[str] = []
    warnings: list[str] = []
    offered = {t["function"]["name"]: t["function"].get("parameters") or {} for t in scenario.tools}
    names = [c.name for c in result.tool_calls]
    decoded: list[tuple[str, dict[str, Any]]] = []
    for i, call in enumerate(result.tool_calls):
        if call.name not in offered:
            problems.append(f"call {i} names {call.name!r}, which is not an offered tool")
        try:
            args = decode_arguments(call.arguments_raw)
        except ValueError as e:
            # Never quote a truncated server value. A cut can leave a key fragment
            # in the middle of a longer diagnostic, beyond the final filter's reach.
            reason = str(e) if len(str(e)) <= 80 else type(e).__name__
            problems.append(f"call {i} ({call.name}) arguments are not valid JSON: {reason}")
            continue
        if not isinstance(args, dict):
            problems.append(f"call {i} ({call.name}) arguments are {type(args).__name__}, not a JSON object")
            continue
        decoded.append((call.name, args))
        if call.name in offered:
            problems += [f"call {i} ({call.name}): {m}" for m in _schema_errors(args, offered[call.name])]

    problems += _find_leaks("content", [result.content or ""], markers)
    found_in_reasoning = _found_markers([result.reasoning_content or ""], markers)
    problems += [
        f"reasoning delimiter {m!r} leaked into reasoning_content (the reasoning parser did not strip it)"
        for m in found_in_reasoning
        if m in reasoning_delimiters
    ]
    in_reasoning = [m for m in found_in_reasoning if m not in reasoning_delimiters]
    if in_reasoning:
        warnings.append(REASONING_MARKER_WARNING.format(markers=", ".join(map(repr, in_reasoning))))
    problems += _find_leaks("a tool name", names, markers)
    problems += _find_leaks("tool arguments", [s for _, a in decoded for s in _strings(a)], markers)
    all_text = [
        result.content or "",
        result.reasoning_content or "",
        *(c.arguments_raw or "" for c in result.tool_calls),
    ]
    if any("�" in t for t in all_text):
        problems.append("U+FFFD replacement character in output (broken UTF-8 decoding)")

    calls_wrong = False
    if exp.tool_names:
        need = max(exp.min_calls, len(exp.tool_names))
        if exp.exact_calls and len(names) != len(exp.tool_names):
            problems.append(f"expected exactly {len(exp.tool_names)} tool call(s) {list(exp.tool_names)}, got {names}")
            calls_wrong = len(names) < len(exp.tool_names)
        elif len(names) < need:
            problems.append(f"expected at least {need} tool call(s) {list(exp.tool_names)}, got {names}")
            calls_wrong = True
        elif not _is_subsequence(exp.tool_names, names):
            problems.append(f"expected calls {list(exp.tool_names)} in order, got {names}")
            calls_wrong = True
    elif names:
        problems.append(f"expected no tool call, got {names}")
    for tool, keys in exp.required_argument_keys.items():
        for name, args in decoded:
            if name != tool:
                continue
            if missing := [k for k in keys if k not in args]:
                problems.append(f"{tool} call is missing argument(s) {missing}")
            declared = offered.get(tool, {}).get("properties") or {}
            checked = {*declared, *keys}
            if blank := [k for k, v in args.items() if k in checked and _has_blank(v, declared.get(k, {}))]:
                problems.append(f"{tool} call has empty argument(s) {blank}")
    # Avoid diagnosing missing or malformed calls a second time as wrong values.
    if not problems:
        for tool, fields in exp.argument_values.items():
            for key, expected in fields.items():
                raw = [args.get(key) for name, args in decoded if name == tool]
                actual = Counter(_argument_value(tool, key, v) for v in raw if isinstance(v, str))
                wanted = Counter(_argument_value(tool, key, v) for v in expected)
                if actual.total() != len(raw) or actual != wanted:
                    summary = f"matched {(actual & wanted).total()} of {len(expected)}"
                    # Keep terminal output on one line. Never print part of a long value
                    # or echo a value from an authenticated request in this diagnostic.
                    if show_argument_values and all(isinstance(v, str) and len(v) <= 120 for v in raw):
                        received = json.dumps(raw, ensure_ascii=True)
                        if len(received) <= 120:
                            summary = f"got {received}"
                    problems.append(
                        f"argument value mismatch for {tool}.{key}: expected {list(expected)} in any order, {summary}"
                    )
    if exp.argument_contains:
        values = [s for _, a in decoded for s in _strings(a)]
        lost = [s for s in exp.argument_contains if not any(s in v for v in values)]
        if lost and decoded:
            problems.append(f"argument values lost {lost}; got {[a for _, a in decoded]}")
    if exp.expect_content is True and not (result.content or "").strip():
        problems.append("expected a content answer, got none")
    if exp.expect_content is False and (result.content or "").strip():
        problems.append("expected no content, got a content answer")
    if exp.expect_reasoning is True and not result.reasoning_content:
        problems.append("expected reasoning_content, got none")
    if exp.expect_reasoning is False and result.reasoning_content:
        problems.append("expected no reasoning_content")

    if problems:
        if calls_wrong and in_reasoning:
            problems.append(
                f"hint: reasoning_content contains {', '.join(map(repr, in_reasoning))}, "
                "so the call may have been written inside the reasoning"
            )
        return "fail", "; ".join(problems), tuple(warnings)
    return "pass", _describe(result, decoded), tuple(warnings)


def _describe(result: ParseResult, decoded: list[tuple[str, dict[str, Any]]]) -> str:
    parts = []
    if decoded:
        parts.append(" ".join(f"{name}({','.join(args)})" for name, args in decoded))
    if result.content and result.content.strip():
        parts.append(f"content {len(result.content)} chars")
    parts.append("reasoning_content: " + ("yes" if result.reasoning_content else "no"))
    return "; ".join(parts)


def _schema_errors(args: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    import jsonschema  # lazy: main env only

    validator = jsonschema.Draft202012Validator(schema)
    return [f"{e.json_path}: {e.message}" for e in validator.iter_errors(args)][:3]


def _shape(result: ParseResult) -> dict[str, Any]:
    calls = []
    for c in result.tool_calls:
        try:
            args = decode_arguments(c.arguments_raw)
            keys: Any = sorted(args) if isinstance(args, dict) else "<non-object>"
        except (ValueError, RecursionError):
            keys = "<invalid json>"
        calls.append((c.name, keys))
    return {
        "tool_calls": calls,
        "content": bool((result.content or "").strip()),
        "reasoning_content": bool(result.reasoning_content),
    }


def compare_modes(nonstream: ParseResult, stream: ParseResult) -> tuple[ProbeStatus, str | None]:
    """Structural stream-vs-non-stream comparison: tool names and argument keys
    in order, and presence of content and reasoning. Values are not compared
    (two sampled generations may word things differently)."""
    a, b = _shape(nonstream), _shape(stream)
    diffs = [f"{k}: non-stream {a[k]!r} vs stream {b[k]!r}" for k in a if a[k] != b[k]]
    if diffs:
        return "fail", "; ".join(diffs) + " (both sampled at temperature 0; rerun to rule out nondeterminism)"
    return "pass", None


# --------------------------------------------------------------------------- driver


def _run_one(
    base_url: str,
    model: str,
    scenario: Scenario,
    stream: bool,
    api_key: str | None,
    timeout_s: float,
    api: Api = "chat",
    opener: urllib.request.OpenerDirector | None = None,
    limits: ResponseLimits | None = None,
) -> ProbeOutcome:
    """One scenario in one mode. Whatever the reply holds, this returns an outcome, so the others still report."""
    status: ProbeStatus
    try:
        return _run_scenario(base_url, model, scenario, stream, api_key, timeout_s, api, opener, limits)
    except RecursionError:
        status, detail = "fail", "the reply is nested too deeply to check"
    except Exception as e:  # a bug in the probe; the text of ``e`` could quote the reply, so only its type is shown
        status, detail = "error", f"the probe could not judge this reply ({type(e).__name__}); please report it"
    return ProbeOutcome(scenario.id, stream, status, detail, 0.0, api=api)


def _run_scenario(
    base_url: str,
    model: str,
    scenario: Scenario,
    stream: bool,
    api_key: str | None,
    timeout_s: float,
    api: Api,
    opener: urllib.request.OpenerDirector | None,
    limits: ResponseLimits | None,
) -> ProbeOutcome:
    try:
        resp = chat_response(
            base_url,
            model,
            scenario,
            stream=stream,
            api_key=api_key,
            timeout_s=timeout_s,
            api=api,
            opener=opener,
            limits=limits,
        )
    except ProbeRequestError as e:
        return ProbeOutcome(scenario.id, stream, _error_status(e), str(e), 0.0, api=api)
    status, detail, warnings = _judge(scenario, resp, api_key, api)
    if not scenario.followup_results:
        return ProbeOutcome(
            scenario.id, stream, status, detail, resp.latency_s, resp.result, warnings=warnings, api=api
        )

    # A two-request sequence. The outcome keeps the first reply as ``observed``, so the
    # structural comparison judges the call turn in both modes.
    def done(status: ProbeStatus, detail: str | None, latency: float, more: tuple[str, ...] = ()) -> ProbeOutcome:
        return ProbeOutcome(
            scenario.id, stream, status, detail, latency, resp.result, warnings=(*warnings, *more), api=api
        )

    if status != "pass":
        return done("fail", f"{detail}; follow-up not sent", resp.latency_s)
    ids = resp.call_ids
    if missing := [i for i, cid in enumerate(ids) if cid is None]:
        return done(
            "fail",
            f"tool call(s) {missing} have no id to send the result back under; follow-up not sent",
            resp.latency_s,
        )
    if len(set(ids)) != len(ids):
        return done(
            "fail",
            f"duplicate call ids: {len(set(ids))} distinct among {len(ids)} calls; follow-up not sent",
            resp.latency_s,
        )
    calls = resp.result.tool_calls
    # The first reply passed, so every call is get_weather with one of the expected cities.
    results = [
        scenario.followup_results[_argument_value("get_weather", "city", decode_arguments(c.arguments_raw)["city"])]
        for c in calls
    ]
    assistant = {
        "role": "assistant",
        "content": resp.result.content,
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": c.name, "arguments": c.arguments_raw}}
            for cid, c in zip(ids, calls, strict=True)
        ],
    }
    outputs = [{"role": "tool", "tool_call_id": cid, "content": r} for cid, r in zip(ids, results, strict=True)]
    followup = replace(
        scenario,
        messages=(*scenario.messages, assistant, *outputs),
        expect=ProbeExpectation(expect_content=True),
        followup_results={},
    )
    try:
        reply = chat_response(
            base_url,
            model,
            followup,
            stream=stream,
            api_key=api_key,
            timeout_s=timeout_s,
            api=api,
            opener=opener,
            limits=limits,
        )
    except ProbeRequestError as e:
        # Like any request error: no observation, so the comparison row is skipped.
        detail = f"follow-up with the received call ids failed: {e}"
        return ProbeOutcome(scenario.id, stream, _error_status(e), detail, resp.latency_s, warnings=warnings, api=api)
    status, second, judged = _judge(followup, reply, api_key, api)
    latency = resp.latency_s + reply.latency_s
    more = tuple(f"follow-up: {w}" for w in judged)
    if status != "pass":
        return done("fail", f"follow-up: {second}", latency, more)
    return done("pass", f"{detail}; {len(ids)} unique call ids; follow-up: {second}", latency, more)


def _error_status(e: ProbeRequestError) -> ProbeStatus:
    return "fail" if isinstance(e, MalformedReply) else "error"


def _judge(
    scenario: Scenario, resp: ChatResponse, api_key: str | None, api: Api
) -> tuple[ProbeStatus, str | None, tuple[str, ...]]:
    """``evaluate_with_warnings`` plus the response's protocol problems and a cut-off (which fail) and warnings."""
    status, detail, judged = evaluate_with_warnings(scenario, resp.result, show_argument_values=not api_key)
    problems = list(resp.problems)
    reason = resp.finish_reason  # chat finish_reason or Responses status
    if reason in (CUT_OFF_REASONS if api == "chat" else _UNFINISHED_STATUSES):
        if reason in ("length", "max_tokens", "model_length", "incomplete"):
            problems.append(f"the reply was cut off ({reason!r}): check the server's output and context limits")
        else:
            problems.append(f"the server did not finish the reply ({reason!r})")
    if problems:
        protocol = "; ".join(problems)
        detail = f"{protocol}; {detail}" if status == "fail" else protocol
        status = "fail"
    return status, detail, (*resp.warnings, *judged)


def probe(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    scenarios: Sequence[Scenario] | None = None,
    stream_modes: Sequence[bool] = (False, True),
    timeout_s: float = 60.0,
    concurrency: int | None = None,
    apis: Sequence[Api] = ("chat",),
    opener: urllib.request.OpenerDirector | None = None,
    limits: ResponseLimits | None = None,
) -> ProbeReport:
    """Run every scenario in every stream mode against each API of the endpoint.

    Requests run on ``concurrency`` threads: by default one for a server on this machine, which may handle one
    request at a time, and 4 otherwise. The report order is fixed (API order, scenario order, then non-stream,
    stream, and the equivalence row when both modes ran). ``timeout_s`` is the longest wait for data. Unless
    ``limits`` is given, a whole reply may take twice that. Raises ``ValueError`` for a key
    that :func:`check_api_key` refuses.
    """
    check_api_key(api_key)
    if concurrency is None:
        concurrency = 1 if _is_this_machine(base_url) else 4
    limits = limits or ResponseLimits(deadline_s=2 * timeout_s)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chosen = BUILTIN_SCENARIOS if scenarios is None else scenarios
    todo = [(api, sc, mode) for api in apis for sc in chosen for mode in stream_modes]
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        done = list(
            pool.map(
                lambda job: _run_one(base_url, model, job[1], job[2], api_key, timeout_s, job[0], opener, limits), todo
            )
        )

    outcomes: list[ProbeOutcome] = []
    for api in apis:
        for sc in chosen:
            mine = {o.stream: o for (a, s, _), o in zip(todo, done, strict=True) if a == api and s is sc}
            outcomes += [mine[m] for m in stream_modes]
            if False in mine and True in mine:
                ns, st = mine[False], mine[True]
                status, detail = (
                    ("skip", "no readable reply in one of the modes")
                    if ns.observed is None or st.observed is None
                    else compare_modes(ns.observed, st.observed)
                )
                outcomes.append(ProbeOutcome(sc.id, True, status, detail, 0.0, check=EQUIVALENCE_CHECK, api=api))
    finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Judge the original replies first. Filter every free-text field before returning
    # the report so Python callers, CLI text and CLI JSON see the same observations.
    report = ProbeReport(safe_url(base_url), model, started, tuple(outcomes), finished_at=finished)
    if not api_key:
        return report
    clean = redact_report(report.to_dict(), api_key)
    filtered = tuple(
        replace(
            o,
            detail=row["detail"],
            warnings=tuple(row["warnings"]),
            observed=ParseResult.from_dict(row["observed"]) if row["observed"] is not None else None,
        )
        for o, row in zip(outcomes, clean["outcomes"], strict=True)
    )
    return replace(report, base_url=clean["base_url"], model=clean["model"], outcomes=filtered)
