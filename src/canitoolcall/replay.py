"""Is it the parser or the model? The engine behind ``canitoolcall replay``.

Takes one captured reply (raw text or token ids) and runs it through a pinned
engine's own parser, without and with streaming. There is no expected parse, so
the conclusions are limited to what the capture itself can show:

* the parser contradicts itself between modes, or raises
* the model wrote a call whose JSON is broken, or called a tool that was not offered (:func:`scan_calls`)
* the parse is clean, but the server returned something else
* anything else is ``unclear``, never a guess

The capture is only handed to the local engine worker.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from canitoolcall import SPEC_VERSION
from canitoolcall.adapters.base import ToolSpec
from canitoolcall.checks import check_arguments_json, check_arguments_schema, compare, describe_difference
from canitoolcall.chunking import DEFAULT_STRATEGIES, synthetic_strategies
from canitoolcall.fixtures import (
    Family,
    Finish,
    Fixture,
    Provenance,
    ReferenceModel,
    TokenizerPin,
    load_families,
    load_fixtures,
)
from canitoolcall.lookup import clean
from canitoolcall.probe import CUT_OFF_REASONS, ProbeRequestError, _parse_message, iter_sse_data
from canitoolcall.results import Observation, ParseResult, Status, StreamAccumulator
from canitoolcall.runner import WorkerClient, tokens_per_step

REPLAY_SCHEMA_VERSION = "1.0"

REPLAY_ENGINES = ("vllm", "sglang")
"""Engines whose adapters can start from captured token ids."""

NONSTREAM = "nonstream"

CONCLUSIONS: dict[str, str] = {
    "none": "no problem found on this text",
    "parser": "the parser",
    "model": "the model",
    "model_and_parser": "the model, and the parser does not handle it cleanly",
    "truncated": "the reply is cut off, so neither the parser nor the model can be blamed",
    "setup": "not this parser version: look at the server's version, parser flags or chat template",
    "unclear": "can't tell from this capture",
}


class ReplayError(ValueError):
    """The capture cannot be read or replayed."""


# --------------------------------------------------------------------------- reading a capture


@dataclass(frozen=True)
class Reply:
    """What a saved chat-completions reply holds."""

    parsed: ParseResult
    streamed: bool
    token_ids: tuple[int, ...] | None
    finish_reason: str | None
    model: str | None
    fingerprint: str | None = None
    notes: tuple[str, ...] = ()
    incomplete: bool = False
    """The capture does not hold the whole reply, whatever the server says about it."""

    @property
    def cut_off(self) -> bool:
        return self.incomplete or self.finish_reason in CUT_OFF_REASONS

    @property
    def server_version(self) -> str | None:
        """The version in vLLM's default ``system_fingerprint`` (``vllm-0.35.0-...``)."""
        m = re.match(r"vllm-(\d[^-]*)", self.fingerprint or "")
        return m.group(1) if m else None


def _token_ids(choice: Mapping[str, Any]) -> list[int] | None:
    """``token_ids`` (vLLM) or ``response_token_ids`` (SGLang) of one choice."""
    ids = choice.get("token_ids")
    if ids is None:
        ids = choice.get("response_token_ids")
    if ids is None:
        return None
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ReplayError("the reply's token ids are not a list of non-negative integers")
    return ids


def _stream_chunks(text: str) -> list[dict[str, Any]]:
    chunks = []
    for data in iter_sse_data(line.encode("utf-8") for line in text.split("\n")):
        if data.strip() == "[DONE]":
            break
        chunks.append(json.loads(data))
    return chunks


def read_reply(text: str) -> Reply:
    """Read a saved reply: one JSON object, or the ``data:`` lines of a stream."""
    try:
        if text.lstrip().startswith("{"):
            return _read_json_reply(json.loads(text))
        chunks = _stream_chunks(text)
        if not chunks:
            raise ReplayError("the reply is neither a JSON object nor a stream of 'data:' lines")
        return _read_stream(chunks)
    except ReplayError:
        raise
    except ProbeRequestError as e:
        raise ReplayError(f"the reply has no answer to replay: {e}") from e
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError) as e:
        raise ReplayError(f"the reply is not a chat-completions reply ({type(e).__name__}: {e})") from e


def _usage_note(usage: Any, ids: Sequence[int] | None) -> tuple[str, ...]:
    count = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    if ids is None or not isinstance(count, int) or count == len(ids):
        return ()
    return (f"the reply reports {count} completion tokens but holds {len(ids)} token ids, so it may be incomplete",)


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _read_json_reply(payload: Mapping[str, Any]) -> Reply:
    parsed = _parse_message(payload, 0.0)
    choices = payload["choices"]
    ids = _token_ids(choices[0])
    others = len(choices) > 1  # usage then counts every choice
    short = () if others else _usage_note(payload.get("usage"), ids)
    return Reply(
        parsed=parsed.result,
        streamed=False,
        token_ids=tuple(ids) if ids is not None else None,
        finish_reason=parsed.finish_reason,
        model=_string(payload.get("model")),
        fingerprint=_string(payload.get("system_fingerprint")),
        notes=("only the first choice is replayed",) if others else short,
        incomplete=bool(short),
    )


def _read_stream(chunks: Iterable[Mapping[str, Any]]) -> Reply:
    acc = StreamAccumulator()
    ids: list[int] | None = None
    finish = model = fingerprint = usage = None
    others = False
    seen = False
    for chunk in chunks:
        if chunk.get("error"):
            raise ReplayError(f"the stream holds an error: {json.dumps(chunk['error'], ensure_ascii=False)[:300]}")
        model = model or _string(chunk.get("model"))
        fingerprint = fingerprint or _string(chunk.get("system_fingerprint"))
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or ():
            if choice.get("index", 0) != 0:
                others = True
                continue
            seen = True
            acc.add_openai_delta(choice.get("delta") or {})
            finish = choice.get("finish_reason") or finish
            if (new := _token_ids(choice)) is not None:
                ids = [*(ids or ()), *new]
    if not seen:
        raise ReplayError("the stream has no choices")
    short = () if others else _usage_note(usage, ids)
    notes = ("only the first choice is replayed",) if others else short
    if finish is None:
        notes += ("the stream has no finish_reason, so it is incomplete",)
    return Reply(
        parsed=acc.result(),
        streamed=True,
        token_ids=tuple(ids) if ids is not None else None,
        finish_reason=finish,
        model=model,
        fingerprint=fingerprint,
        notes=notes,
        incomplete=bool(short) or finish is None,
    )


_TEMPLATE_THINKING = ("enable_thinking", "thinking")

_CHANGES_PARSE: dict[str, Any] = {
    "parallel_tool_calls": True,
    "include_reasoning": True,
    "separate_reasoning": True,
    "stream_reasoning": True,
    "skip_special_tokens": True,
    "response_format": None,
    "structured_outputs": None,
    "stop": None,
    "stop_token_ids": None,
    "reasoning_effort": None,
    "chat_template": None,
    "continue_final_message": False,
}
"""Request fields that can change a reply's parse and are not replayed, with the value that has no effect."""


@dataclass(frozen=True)
class Request:
    tools: tuple[ToolSpec, ...]
    thinking: bool | None = None
    model: str | None = None
    changed: tuple[str, ...] = ()
    """Fields set in the request that can change the parse and are not replayed."""


def read_tools(value: Any) -> tuple[ToolSpec, ...]:
    def usable(tool: Any) -> bool:
        fn = tool.get("function") if isinstance(tool, Mapping) and tool.get("type", "function") == "function" else None
        return (
            isinstance(fn, Mapping)
            and isinstance(fn.get("name"), str)
            and isinstance(fn.get("parameters"), (Mapping, type(None)))
        )

    if not isinstance(value, list) or not all(map(usable, value)):
        raise ReplayError(
            'tools must be a list of {"type": "function", "function": {"name": ..., "parameters": {...}}} objects'
        )
    return tuple(value)


def read_request(body: Any) -> Request:
    """The parts of a chat-completions request that reach the parser."""
    if not isinstance(body, Mapping):
        raise ReplayError("the request is not a JSON object")
    tools = read_tools(body.get("tools") or [])
    choice = body.get("tool_choice")
    if choice not in (None, "auto") and tools:
        raise ReplayError(
            f"tool_choice {json.dumps(choice, ensure_ascii=False)} takes another path through the server; "
            "only 'auto' can be replayed"
        )
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, Mapping):
        raise ReplayError("chat_template_kwargs is not a JSON object")
    thinking = next((kwargs[k] for k in _TEMPLATE_THINKING if isinstance(kwargs.get(k), bool)), None)
    ignored = [k for k, default in _CHANGES_PARSE.items() if body.get(k) not in (None, default, [], "")]
    ignored += [f"chat_template_kwargs.{k}" for k in kwargs if k not in _TEMPLATE_THINKING]
    return Request(tools, thinking, _string(body.get("model")), tuple(ignored))


# --------------------------------------------------------------------------- choosing the model


def resolve_model(model: str, family: str | None = None, revision: str | None = None) -> tuple[Family, ReferenceModel]:
    """The family and tokenizer pin for ``model``; raises :class:`ReplayError` with what to pass instead."""
    families = load_families()
    if family is not None and family not in families:
        raise ReplayError(f"unknown family {family!r}; choose from {', '.join(families)}")
    for fam in families.values():
        for ref in fam.reference_models:
            if ref.repo.lower() == model.lower() and family in (None, fam.slug):
                if revision is not None and revision != ref.revision:
                    ref = replace(ref, revision=revision, mirror=None)
                return fam, ref
    named = {m.lower(): (m, f.family) for f in load_fixtures() for m in f.models}
    repo, slug = named.get(model.lower(), (model, None))
    slug = family or slug
    if slug is None:
        raise ReplayError(
            f"{model!r} is not in the corpus. Pass its Hugging Face ID with --model, and for a model we do not list, "
            f"--family (one of {', '.join(families)}) and --revision"
        )
    fam = families[slug]
    if revision is None:
        pinned = ", ".join(r.repo for r in fam.reference_models)
        raise ReplayError(
            f"no pinned tokenizer for {repo}: pass --revision with the commit your server uses. "
            f"Pinned models of the {slug} family: {pinned}"
        )
    stops = tuple(dict.fromkeys(s for r in fam.reference_models for s in r.stop_tokens))
    return fam, ReferenceModel(repo, revision, stop_tokens=stops, tokenizer_mode=fam.reference_models[0].tokenizer_mode)


# --------------------------------------------------------------------------- evidence in the raw text

# The markers below are the formats' real ones, including DeepSeek's look-alike characters.
_CALL_JSON: dict[str, re.Pattern[str]] = {
    "qwen3-hermes": re.compile(r"<tool_call>\s*(?=\{)"),
    "kimi": re.compile(r"<\|tool_call_argument_begin\|>\s*(?=\{)"),
    "deepseek": re.compile(r"<｜tool▁sep｜>(?:[^\n{]*\n```json\n)?\s*(?=\{)"),  # noqa: RUF001
    "mistral": re.compile(r"(?:\[TOOL_CALLS\]\s*(?=\{|\[\s*\{)|\[ARGS\]\s*(?=\{))"),
    "llama": re.compile(r"<\|python_tag\|>\s*(?=\{)"),
    "gpt-oss": re.compile(r"to=functions\.[^<]*(?:<\|(?:channel|constrain)\|>[^<]*)*<\|message\|>\s*(?=\{)"),
}
"""What comes right before a call's JSON, for the formats that write arguments as JSON."""

_CALL_NAME: dict[str, re.Pattern[str]] = {
    "kimi": re.compile(
        r"<\|tool_call_begin\|>\s*(?:functions\.)?([^\s<]+?)(?::\d+)?\s*<\|tool_call_argument_begin\|>"
        r'|<\|open\|>call tool="([^"]+)"'
    ),
    "deepseek": re.compile(
        r"<｜tool▁call▁begin｜>(?:function<｜tool▁sep｜>([^\s<]+)\n|([^\s<]+)<｜tool▁sep｜>\s*\{)"  # noqa: RUF001
        r'|calls>\s*<｜DSML｜\s*invoke name="([^"]+)"'  # noqa: RUF001
    ),
    "mistral": re.compile(r"\[TOOL_CALLS\]\s*([^\s\[]+)(?=\[(?:ARGS|CALL_ID)\])"),
    "gpt-oss": re.compile(r"to=functions\.([^\s<]+)"),
    "qwen3-xml": re.compile(r"<tool_call>\s*<function=([^>\s]+)>"),
    "qwen4": re.compile(r"<tool_call>\s*<function=([^>\s]+)>"),
    "nemotron": re.compile(r"<tool_call>\s*<function=([^>\s]+)>"),
    "seed-oss": re.compile(r"<seed:tool_call>\s*<function=([^>\s]+)>"),
    "minimax": re.compile(r'<minimax:tool_call>\s*<invoke name="([^"]+)"'),
    "glm": re.compile(r"<tool_call>([^\s<]+)\s*(?=<arg_key>|</tool_call>)"),
    "gemma4": re.compile(r"<\|tool_call>call:([^\s{<]+)"),
}
"""Where a call names its tool, for the formats that keep the name outside the JSON."""

_THINK_OPEN = re.compile(r"\s*(?:<(?:seed:)?think>|\[THINK\])")
_THINK_CLOSE = re.compile(r"</(?:seed:)?think>|\[/THINK\]")

_CALL_MARKUP = re.compile(
    r"tool[_▁]calls?|TOOL_CALLS|DSML|<\|python_|to=functions|<function=|<invoke|<\|open\|>(?:tools|call)"
)

_DECODER = json.JSONDecoder()


_CALL_OPEN = re.compile(
    r"(?:^|\n)\s*<(?:\w+:)?tool_call>|<\|tool_call_begin\|>|<｜tool▁call▁begin｜>"  # noqa: RUF001
    r"|\[TOOL_CALLS\]|<\|python_tag\|>|to=functions\."
)
_CALL_CLOSE = re.compile(r"</(?:\w+:)?tool_call>|<\|tool_call_end\|>|<｜tool▁call▁end｜>")  # noqa: RUF001


def after_reasoning(text: str) -> str:
    """``text`` after its leading reasoning block; empty when that block never closes.

    The block may have been opened by the prompt. Reasoning markers further on
    belong to the answer, for example inside an argument.
    """
    opened = _THINK_OPEN.match(text)
    close = _THINK_CLOSE.search(text)
    if close is None:
        return "" if opened else text
    if not opened:
        before = text[: close.start()]
        calls = list(_CALL_OPEN.finditer(before))
        if calls and not _CALL_CLOSE.search(before, calls[-1].end()):
            return text  # the marker is inside a call
    return text[close.end() :]


@dataclass(frozen=True)
class CallScan:
    """The calls visible in the raw text, found without a parser."""

    sound: int = 0
    """Calls whose JSON decodes."""
    problems: tuple[str, ...] = ()
    """What is wrong with the JSON of the other calls."""
    names: tuple[str, ...] = ()
    """Tools that calls name."""
    quoted: tuple[str, ...] = ()
    """Names from markup that may only be an example in the answer's prose."""
    odd: tuple[str, ...] = ()
    """Calls with sound JSON of another shape than the format's. Some parsers accept them."""


_PROSE_MARKERS = ("qwen3-hermes", "qwen3-xml", "qwen4", "nemotron", "glm", "minimax", "seed-oss")
"""Formats whose call markers a model can also write in prose, as plain-looking tags."""


def _mid_prose(family: str, text: str, start: int) -> bool:
    """Whether the markup at ``start`` is in the middle of a sentence or opens a code block, like an example."""
    before = text[:start].rstrip(" \t")
    in_sentence = before != "" and not before.endswith(("\n", ">"))
    return family in _PROSE_MARKERS and (in_sentence or re.search(r"```\w*\s*$", before) is not None)


def _is_example(family: str, text: str, opener: re.Match[str], error: int, tools: Collection[str]) -> bool:
    """Whether call JSON that fails to decode at ``error`` is a description of the format and not a call."""
    if family not in _PROSE_MARKERS:
        return False
    name = re.match(r'\{\s*"name"\s*:\s*"([^"<]+)"', text[opener.end() :])
    if name is None or re.match(r"\.\.\.|…|<\w", text[error:]):
        return True
    return name.group(1) not in tools and _mid_prose(family, text, opener.start())


def scan_calls(family: str, text: str, tools: Collection[str]) -> CallScan:
    """Look for calls in ``text``, after the reasoning. Empty when no tools were offered.

    Built to miss a problem rather than invent one. JSON is only judged where
    it directly follows a call marker, in the formats of :data:`_CALL_JSON`.
    """
    if not tools:
        return CallScan()
    text = after_reasoning(text)
    found: list[tuple[str, int]] = []
    if family in _CALL_NAME:
        found = [(next(filter(None, m.groups())), m.start()) for m in _CALL_NAME[family].finditer(text)]
    opener = _CALL_JSON.get(family)
    problems: list[str] = []
    odd: list[str] = []
    sound = pos = 0
    while opener is not None and (m := opener.search(text, pos)):
        start = pos = m.end()
        try:
            value, pos = _DECODER.raw_decode(text, start)
        except RecursionError:
            problems.append("a call's JSON is nested too deeply to read")
            continue
        except json.JSONDecodeError as e:
            if _is_example(family, text, m, e.pos, tools):
                continue
            if not text[e.pos :].strip():
                problems.append("a call's JSON stops before it is complete")
            else:
                problems.append(f"a call's JSON is broken: {e.msg} at {text[max(start, e.pos - 20) : e.pos + 20]!r}")
            continue
        rest = text[pos:].lstrip()
        if rest[:1] in ("}", "]"):
            problems.append(f"a call's JSON has an extra {rest[0]!r} after it")
            continue
        sound += 1
        if family == "qwen3-hermes" and "arguments" not in value and not _mid_prose(family, text, m.start()):
            odd.append(f'a call has no "arguments", only {", ".join(map(repr, value)) or "an empty object"}')
        if family in ("qwen3-hermes", "llama", "mistral") and not m.group().startswith("[ARGS]"):
            calls = value if isinstance(value, list) else [value]
            found += [(c["name"], m.start()) for c in calls if isinstance(c, dict) and isinstance(c.get("name"), str)]
    quoted = [name for name, start in found if _mid_prose(family, text, start)]
    names = [name for name, start in found if not _mid_prose(family, text, start)]
    return CallScan(sound, *(tuple(dict.fromkeys(x)) for x in (problems, names, quoted, odd)))


# --------------------------------------------------------------------------- judging


@dataclass(frozen=True)
class Finding:
    code: str
    detail: str


@dataclass(frozen=True)
class Report:
    """One replayed capture. ``conclusion`` is a key of :data:`CONCLUSIONS`."""

    engine: str
    engine_version: str
    model: str
    family: str
    parser_config: Mapping[str, Any]
    raw_output: str
    observation: Observation
    conclusion: str
    findings: tuple[Finding, ...]
    server: ParseResult | None = None
    server_streamed: bool = False
    server_matches: bool | None = None
    notes: tuple[str, ...] = ()
    skipped: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "conclusion": self.conclusion,
            "findings": [vars(f) for f in self.findings],
            "engine": {"name": self.engine, "version": self.engine_version},
            "model": self.model,
            "family": self.family,
            "raw_output": self.raw_output,
            **self.observation.to_dict(),
            "skipped": dict(self.skipped),
            "server": (
                None
                if self.server is None
                else {"streamed": self.server_streamed, "matches": self.server_matches, "parse": self.server.to_dict()}
            ),
            "notes": list(self.notes),
            "parser_config": dict(self.parser_config),
        }


def _label(strategies: Iterable[str]) -> str:
    """Plain words for chunking strategy ids: how the tokens were grouped into deltas."""
    names = {NONSTREAM: "without streaming", "one": "all at once", "token": "token by token"}
    names["special"] = "split at special tokens"
    ids = list(strategies)
    groups = [i.split(":")[1] for i in ids if i.startswith("rand:")]
    words = [names.get(i, i) for i in ids if not i.startswith("rand:")]
    return ", ".join([*words, *(["random groups " + "/".join(groups)] if groups else [])])


def _differs(a: ParseResult, b: ParseResult) -> bool:
    return compare(a, b) is Status.FAIL  # whitespace alone is not a difference


def _tool_names(fixture: Fixture) -> list[str]:
    return [str(t["function"]["name"]) for t in fixture.tools]


def _call_without_parse(fixture: Fixture, obs: Observation) -> bool:
    """Whether the raw text seems to call an offered tool although the non-streaming parse has no call.

    Includes calls in a format the parser does not know, and calls inside reasoning that never closed.
    """
    names = _tool_names(fixture)
    if not names or obs.nonstream.tool_calls:
        return False
    answer = after_reasoning(fixture.raw_output) or fixture.raw_output
    tool = "|".join(map(re.escape, names))
    return bool(
        _CALL_MARKUP.search(answer)
        or answer.lstrip()[:1] in ("{", "[")
        or re.search(rf'"\w+"\s*:\s*"(?:{tool})"|<(?:{tool})[\s/>]|(?<![\w.])(?:{tool})\s*\(', answer)
    )


def _unknown_tools(fixture: Fixture, scan: CallScan, parses: Iterable[ParseResult]) -> tuple[list[str], list[str]]:
    """``(certain, possible)``: tools the raw text calls although they were not offered.

    Only possible when a call also names an offered tool, because the other
    name may then be markup inside its arguments, or when the markup may be prose.
    """
    offered = _tool_names(fixture)
    unknown = [n for n in scan.names if n not in offered]
    maybe = [n for n in scan.quoted if n not in offered and n not in unknown]
    called = [*scan.names, *(tc.name for p in parses for tc in p.tool_calls)]
    return ([], unknown + maybe) if any(n in offered for n in called) else (unknown, maybe)


def _as_served(parse: ParseResult, changed: Collection[str]) -> list[ParseResult]:
    """``parse`` as a server may return it for request fields that only filter the finished parse."""
    out = [parse]
    if "parallel_tool_calls" in changed:
        out += [replace(p, tool_calls=p.tool_calls[:1]) for p in out]
    if "include_reasoning" in changed:
        out += [replace(p, reasoning_content=None) for p in out]
    return out


_FILTERS = ("parallel_tool_calls", "include_reasoning")


def _doubts(fixture: Fixture, family: Family, obs: Observation) -> list[str]:
    """Reasons not to call the parse clean although no culprit is proven."""
    seen: dict[str, list[str]] = {}
    for label, got in [(NONSTREAM, obs.nonstream), *obs.streams.items()]:
        texts = [got.content, got.reasoning_content]
        texts += [s for tc in got.tool_calls for s in (tc.name, tc.arguments_raw) if isinstance(s, str)]
        leaked = [m for m in family.markers if any(t and m in t for t in texts)]
        if leaked:
            seen.setdefault(f"format markers in the parse: {', '.join(leaked)}", []).append(label)
    for row in [*check_arguments_json(fixture, family, obs), *check_arguments_schema(fixture, family, obs)]:
        if row.status is not Status.PASS:
            seen.setdefault(str(row.detail), []).append(row.strategy)
    out = [f"{detail} ({_label(labels)})" for detail, labels in seen.items()]
    if _call_without_parse(fixture, obs):
        out.append("the raw text looks like a tool call, but the parse has none")
    return out


def judge(
    fixture: Fixture,
    family: Family,
    obs: Observation,
    server: ParseResult | None = None,
    streamed: bool = False,
    changed: Collection[str] = (),
) -> tuple[str, tuple[Finding, ...], bool | None]:
    """``(conclusion, findings, server_matches)`` for one replayed capture.

    ``changed`` is :attr:`Request.changed`.
    """
    parses = {NONSTREAM: obs.nonstream, **obs.streams}
    scan = scan_calls(fixture.family, fixture.raw_output, _tool_names(fixture))
    unknown, maybe_unknown = _unknown_tools(fixture, scan, parses.values())
    model: list[Finding] = []
    if not fixture.truncated:
        model += [Finding("model_json", p) for p in scan.problems]
        model += [Finding("model_tool", f"the model called {n!r}, which was not offered") for n in unknown]

    parser: list[Finding] = []
    raised = {label: p.exception for label, p in parses.items() if p.exception}
    for exc in dict.fromkeys(raised.values()):
        where = _label(label for label, e in raised.items() if e == exc)
        parser.append(Finding("parser_raised", f"the parser raised {exc} ({where})"))
    differing = [s for s, p in obs.streams.items() if _differs(obs.nonstream, p)]
    if differing:
        detail = describe_difference(obs.nonstream, obs.streams[differing[0]], want_label="without streaming")
        parser.append(Finding("modes_differ", f"streaming ({_label(differing)}) and non-streaming disagree: {detail}"))
    # Modes that only disagree about leftover text, with no call found, may both be right to refuse the
    # markup. That is the parser's fault only if the raw text holds a call with sound JSON.
    refused = _call_without_parse(fixture, obs) and not any(p.tool_calls for p in parses.values())
    blame_parser = bool(raised) or (bool(differing) and (scan.sound > 0 or not refused))

    if blame_parser and not fixture.truncated:
        model += [Finding("model_json", o) for o in scan.odd]

    doubts = [Finding("doubt", d) for d in dict.fromkeys(_doubts(fixture, family, obs))]
    doubts += [
        Finding("possible_model_tool", f"the raw text also has a call to {n!r}, which was not offered")
        for n in maybe_unknown
    ]
    setup: list[Finding] = []
    matches: bool | None = None
    if server is not None:
        same_mode = list(obs.streams.values()) if streamed else [obs.nonstream]
        matches = any(not _differs(p, server) for parse in same_mode for p in _as_served(parse, changed))
        if not matches:
            detail = describe_difference(same_mode[0] if same_mode else obs.nonstream, server, want_label="this parser")
            setup.append(Finding("server_differs", f"your server returned something else: {detail}"))
            if other := [c for c in changed if c not in _FILTERS]:
                doubts.append(Finding("doubt", f"the request set {', '.join(other)}, which may explain the difference"))

    if fixture.truncated:
        conclusion = "truncated"
    elif model:
        conclusion = "model_and_parser" if blame_parser else "model"
    elif blame_parser:
        conclusion = "parser"
    elif doubts:
        conclusion = "unclear"
    else:
        conclusion = "setup" if matches is False else "none"
    return conclusion, (*model, *parser, *setup, *doubts), matches


# --------------------------------------------------------------------------- replaying


def _fixture(family: Family, ref: ReferenceModel, text: str, request: Request, **extra: Any) -> Fixture:
    pin = TokenizerPin(ref.mirror[0], ref.mirror[1], ref.tokenizer_mode) if ref.mirror else None
    return Fixture(
        id=f"{family.slug}/capture",
        family=family.slug,
        models=(ref.repo,),
        spec_version=SPEC_VERSION,
        provenance=Provenance("recorded", "local capture", "local", "private"),
        tools=request.tools,
        raw_output=text,
        tokenizer=pin,
        thinking=request.thinking,
        **{"tags": (), "expected": None, "expected_error": None, **extra},
    )


def replay_capture(
    client: WorkerClient,
    family: Family,
    ref: ReferenceModel,
    request: Request,
    *,
    text: str | None = None,
    reply: Reply | None = None,
    truncated: bool = False,
    server_version: str | None = None,
) -> Report:
    """Replay one capture through a started or startable ``client`` and judge it.

    ``text`` wins over the reply's token ids. A stop token at the end is
    removed, because fixtures, and so the adapters, end before it.
    """
    # Only this model, and no default generation prompt: the request decides
    # whether the reply started inside reasoning, so the adapter renders it.
    ref = replace(ref, default_generation_prompt=None)
    fam = replace(family, reference_models=(ref,))
    hello = client.hello()
    ids = reply.token_ids if reply is not None and text is None else None
    stop: str | None = None
    if ids:
        probe = _fixture(fam, ref, "", request)
        decoded = client.request(
            {"op": "decode", "fixture": probe.to_dict(), "family": fam.to_dict(), "ids": list(ids)},
            timeout=client.startup_timeout_s,
        )
        text = str(decoded["text"])
        if decoded["last"] in ref.stop_tokens and text.endswith(decoded["last"]):
            stop, ids = decoded["last"], ids[:-1]
        elif not text:
            raise ReplayError(f"the token ids mean nothing to the tokenizer of {ref.repo}: is that the right model?")
    elif text is not None:
        if ref.tokenizer_mode == "mistral":
            raise ReplayError(
                "raw text is not enough for this model: its tokenizer does not turn [TOOL_CALLS] and the other control "
                "tokens back into what the server's parser saw. Pass a --response with token ids"
            )
        body = text.rstrip("\n")  # a saved file often ends with a newline the model did not write
        if stop := next((s for s in ref.stop_tokens if body.endswith(s)), None):
            text = body
    if text is None:
        raise ReplayError(
            'the reply has no token ids. Repeat the request with "return_token_ids": true, '
            "or pass the raw model text with --text. "
            "(vLLM leaves the ids out when the request sets include_reasoning to false)"
        )
    if stop:
        text = text[: -len(stop)]
    if not text:
        raise ReplayError("the capture is empty: the model wrote nothing before it stopped")
    truncated = truncated or (reply is not None and reply.cut_off)
    fixture = _fixture(fam, ref, text, request, output_token_ids=ids or None, tags=("truncated",) if truncated else ())
    if stop and not truncated and hello["engine"] == "sglang":  # the only replay engine that takes an explicit finish
        fixture = replace(fixture, finish=Finish("stop", stop))

    synthetic = synthetic_strategies([s.id for s in DEFAULT_STRATEGIES], tokens_per_step(hello))
    strategies = [s for s in DEFAULT_STRATEGIES if s.id not in synthetic]
    answer = client.replay(fixture, fam, strategies)
    if not answer.get("supported"):
        raise ReplayError(f"{hello['engine']} {hello['version']} cannot replay {ref.repo}: {answer.get('reason')}")
    obs = Observation.from_dict(answer)
    server = reply.parsed if reply is not None else None
    streamed = reply.streamed if reply is not None else False
    try:
        conclusion, findings, matches = judge(fixture, fam, obs, server, streamed, request.changed)
    except RecursionError:
        raise ReplayError("the call's arguments are nested too deeply to check") from None
    notes = list(reply.notes) if reply is not None else []
    if request.changed:
        notes.insert(0, f"not replayed, and can change the parse: {', '.join(request.changed)}")
    server_version = server_version or (reply.server_version if reply is not None else None)
    if server_version and server_version.split("+")[0] != str(hello["version"]).split("+")[0]:
        notes.insert(0, f"your server runs {server_version}, this replay ran {hello['version']}: parsers may differ")
    return Report(
        engine=hello["engine"],
        engine_version=hello["version"],
        model=ref.repo,
        family=fam.slug,
        parser_config=answer.get("parser_config") or {},
        raw_output=text,
        observation=obs,
        conclusion=conclusion,
        findings=findings,
        server=server,
        server_streamed=streamed,
        server_matches=matches,
        notes=tuple(notes),
        skipped=answer.get("skipped") or {},
    )


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as e:
        raise ReplayError(f"{path} is not valid JSON: {e}") from e


# --------------------------------------------------------------------------- text report


def _show(value: str | None) -> str:
    return "(none)" if value is None else clean(json.dumps(value, ensure_ascii=False))


def _parse_lines(p: ParseResult) -> list[str]:
    lines = [f"  exception  {_show(p.exception)}"] if p.exception else []
    lines += [f"  call       {clean(c.name)} {clean(c.arguments_raw)}" for c in p.tool_calls] or ["  call       (none)"]
    return [*lines, f"  content    {_show(p.content)}", f"  reasoning  {_show(p.reasoning_content)}"]


def render_text(r: Report) -> str:
    cfg = r.parser_config
    clean_parse = r.conclusion in ("none", "setup")
    tool = cfg.get("tool_call_parser") or cfg.get("tool_parser")
    lines = [
        f"{r.engine} {clean(r.engine_version)}  {clean(r.model)}",
        f"parsers: tool {tool or '(none)'}, reasoning {cfg.get('reasoning_parser') or '(none)'}",
        "",
        f"conclusion: {CONCLUSIONS[r.conclusion]}",
        *(f"  - {clean(f.detail)}" for f in r.findings if f.code != "doubt" or r.conclusion == "unclear"),
        *(["  Both modes agree. Check the values against the raw text: they can agree on a wrong one."] * clean_parse),
        "",
        "raw model output",
        *(f"  | {clean(line)}" for line in r.raw_output.splitlines()),
        "",
        "without streaming",
        *_parse_lines(r.observation.nonstream),
    ]
    groups: list[tuple[ParseResult, list[str]]] = []
    for sid, parse in r.observation.streams.items():
        same = next((labels for p, labels in groups if not _differs(p, parse)), None)
        if same is None:
            groups.append((parse, [sid]))
        else:
            same.append(sid)
    for parse, labels in groups:
        lines += ["", f"streaming ({_label(labels)})", *_parse_lines(parse)]
    if r.server is not None:
        verdict = "same as above" if r.server_matches else "different"
        mode = "streaming" if r.server_streamed else "without streaming"
        lines += ["", f"your server ({mode}): {verdict}"]
        if not r.server_matches:
            lines += _parse_lines(r.server)
    if r.notes:
        lines += ["", "notes", *(f"  - {clean(n)}" for n in r.notes)]
    return "\n".join(lines)
