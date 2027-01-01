# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "transformers==5.17.0",
#     "tokenizers==0.23.2",
#     "tiktoken==0.12.0",
#     "huggingface-hub==1.33.0",
#     "jsonschema==4.25.1",
# ]
# ///
"""Build the ``qwen4`` fixture corpus (Qwen4-35B-A3B).

Provenance of every fixture written here:

* ``template_render``: an assistant message rendered by Qwen's OFFICIAL encoder
  ``encoding_qwen4.py`` at a pinned revision, which the repo's tokenizer calls from
  ``apply_chat_template(tokenize=True)``. Only protocol tags become control tokens; the
  same text inside reasoning, content or a call body is encoded as ordinary tokens. So
  ``output_token_ids`` can tell a real tag from a quoted one, and ``raw_output`` cannot.
  Truncated fixtures are token prefixes of renders, which is what ``max_tokens`` produces.
* ``engine_test``: raw strings copied from SGLang's and Ollama's tests, see ``imported.py``.

Every complete output is parsed back from its token ids with the vendor's reference
parser, ``parse_assistant_response_ids``, and must give the fixture's ``expected``. That
parser ignores the tool schema (it turns the string "79110" into a number), so cases
marked ``schema_typed`` check their calls with the vendor's schema-aware parser for
SGLang, ``qwen4_detector.py``, instead. Imported cases where the vendor's parser differs
say so in their notes.

The vendor's code comes from the pinned revision only, was read before it was first run
(2027-01-01), and runs in this script's throwaway environment. Run from the repo root
(deterministic; re-running leaves ``git diff`` clean)::

    uv run --script scripts/fixtures/qwen4/build.py
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.dont_write_bytecode = True  # the vendor's modules are imported from the Hugging Face cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import imported  # noqa: E402
from _shared.core import (  # noqa: E402
    REPO_ROOT,
    Message,
    Provenance,
    Record,
    Rendered,
    assistant,
    call,
    cut_before,
    encode_raw,
    expected_from,
    render,
    sha256_file,
    tool,
    validate_records,
    write_jsonl,
)
from huggingface_hub import hf_hub_download  # noqa: E402

SLUG = "qwen4"
OUT = REPO_ROOT / "fixtures" / SLUG
GENERATOR = f"scripts/fixtures/{SLUG}/build.py"

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
# Same encoder and tokenizer code; tiktoken.model differs only in its line endings (checked 2027-01-01 at 96ea0a85).
MODELS = [REPO, "Qwen/Qwen4-35B-A3B-FP8"]
ENCODER = "encoding_qwen4.py"
TOKENIZER_PIN = {"repo": REPO, "revision": REVISION, "mode": "hf"}
THINK_ON = "<|im_start|>assistant\n<think>"
THINK_OFF = "<|im_start|>assistant\n<think></think>"


VENDOR_FILES = ("tiktoken.model", "tokenizer_config.json", "generation_config.json", ENCODER, "tokenization_qwen4.py",
                "qwen4_detector.py")  # fmt: skip


def _vendor_package() -> Path:
    """Download the vendor's files and make them importable as the package ``qwen4_vendor``.

    Not ``AutoTokenizer``: it refuses to load the tokenizer unless xgrammar (and with it torch) is installed.
    """
    for name in VENDOR_FILES:
        snapshot = Path(hf_hub_download(REPO, name, revision=REVISION)).parent
    package = ModuleType("qwen4_vendor")
    package.__path__ = [str(snapshot)]
    sys.modules[package.__name__] = package
    return snapshot


def _vendor_detector() -> ModuleType:
    """The vendor's ``qwen4_detector.py``. It needs three names from SGLang, which are stood in for here."""
    base = ModuleType("sglang.srt.function_call.base_format_detector")
    base.BaseFormatDetector = object  # type: ignore[attr-defined]
    types = ModuleType("sglang.srt.function_call.core_types")
    types.StreamingParseResult = types.ToolCallItem = SimpleNamespace  # type: ignore[attr-defined]
    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules[name] = ModuleType(name)
    sys.modules[base.__name__], sys.modules[types.__name__] = base, types
    return importlib.import_module("qwen4_vendor.qwen4_detector")


class Vendor:
    """The pinned tokenizer, encoder and reference parsers."""

    def __init__(self) -> None:
        snapshot = _vendor_package()
        tokenization = importlib.import_module("qwen4_vendor.tokenization_qwen4")
        self.tok = tokenization.Qwen4Tokenizer.from_pretrained(snapshot)
        self.parse_ids = importlib.import_module("qwen4_vendor.encoding_qwen4").parse_assistant_response_ids
        self.detector = _vendor_detector()
        gen = json.loads((snapshot / "generation_config.json").read_text())
        self.stop_ids = [int(i) for i in gen["eos_token_id"]]
        url = f"https://huggingface.co/{REPO}/blob/{REVISION}/{ENCODER}"
        self.provenance = Provenance(
            "template_render",
            url,
            REVISION,
            "Apache-2.0",
            GENERATOR,
            sha256_file(snapshot / ENCODER),
            "Qwen Team, Alibaba Cloud",
        )

    def reference(self, ids: list[int], thinking: bool) -> dict[str, Any]:
        """``parse_assistant_response_ids`` on the output with its think prefill, in ``expected`` shape."""
        prefill = self.tok.tokenize_segment("<think>" if thinking else "<think></think>", allow_special=True)
        msg = self.parse_ids([*prefill, *ids], self.tok)
        return {**msg, "content": msg["content"] or None, "reasoning_content": msg["reasoning_content"] or None}

    def typed_calls(self, raw: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = self.detector._calls(raw, tools)
        return calls


# --------------------------------------------------------------------------- tools

TOOLS = [
    tool(
        "get_weather",
        "Get the current weather for a city.",
        {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
        ["city"],
    ),
    tool("search", "Search the web.", {"query": {"type": "string"}, "filters": {"type": "object"}}, ["query"]),
    tool("get_time", "Get the current UTC time. Takes no arguments."),
    tool("echo", "Echo a string back verbatim.", {"text": {"type": "string"}}, ["text"]),
    tool(
        "write_file",
        "Write a text file.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    tool(
        "calculate",
        "Evaluate numbers.",
        {
            "x": {"type": "integer"},
            "y": {"type": "number"},
            "tolerance": {"type": "number"},
            "exact": {"type": "boolean"},
            "limit": {"type": ["integer", "null"]},
            "values": {"type": "array", "items": {"type": "number"}},
        },
        ["x", "y"],
    ),
    tool(
        "create_event",
        "Create a calendar event.",
        {
            "title": {"type": "string"},
            "when": {"type": "object"},
            "attendees": {"type": "array", "items": {"type": "object"}},
        },
        ["title", "when"],
    ),
    tool(
        "lookup_order",
        "Look up an order by its id.",
        {"order_id": {"type": "string"}, "reference": {"type": "string"}},
        ["order_id"],
    ),
]

# --------------------------------------------------------------------------- cases

PARIS = call("get_weather", {"city": "Paris", "unit": "c"})
PARALLEL = [
    call("get_weather", {"city": "Zürich", "unit": "c"}),
    call("search", {"query": 'café "best"', "filters": {"tags": ["a", "b"], "max": 3}}),
]
NEED = "The user wants the current weather in Paris. I'll call get_weather."
ECHO = "The user wants this text echoed."
CODE = '#!/usr/bin/env python3\nif a < b and c > d:\n\tprint("x=\\"1\\"")  # C:\\tmp & more'
LONG = "".join(f"{i:03d}: The quick brown fox jumps over the lazy dog; café, 東京.\n" for i in range(1, 41)) + "end"
QUOTED_CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
SPELLED = "the encoder writes quoted markup as ordinary tokens, never as control tokens"


@dataclass
class Case:
    name: str
    msg: Message
    tags: list[str]
    user: str = "Use the tools to answer."
    thinking: bool = True
    history: list[Message] = field(default_factory=list)
    schema_typed: bool = False
    """The vendor's id parser ignores the tool schema; check the calls with its schema-aware parser."""
    notes: str | None = None


def echo(name: str, text: str, tags: list[str], notes: str, *, schema_typed: bool = False) -> Case:
    msg = assistant(reasoning=ECHO, calls=[call("echo", {"text": text})])
    return Case(name, msg, ["single-call", "reasoning", "reasoning-prefilled", *tags], "Echo it.", notes=notes,
                schema_typed=schema_typed)  # fmt: skip


R = ["reasoning", "reasoning-prefilled"]
CASES = [
    Case("single-call", assistant(reasoning=NEED, calls=[PARIS]), ["single-call", *R]),
    Case(
        "parallel-two-calls",
        assistant(reasoning="Two independent lookups: weather and search.", calls=PARALLEL),
        ["parallel-calls", "nested-json", "unicode", "string-escapes", *R],
        notes="Calls follow each other with nothing between them.",
    ),
    Case("no-call", assistant("2 + 2 = 4.", "Simple arithmetic, no tool needed."), ["no-call", *R]),
    Case(
        "text-before-call",
        assistant("Let me check the current conditions.\n\nOne moment.", NEED, [PARIS]),
        ["single-call", "text-before-call", *R],
        notes="The call follows the text directly; the encoder writes no newline between them.",
    ),
    Case(
        "empty-reasoning-call",
        assistant(calls=[PARIS]),
        ["single-call", "reasoning-prefilled"],
        notes="The prompt opens <think> and the model closes it at once, so the output starts with </think>.",
    ),
    Case(
        "thinking-off-call",
        assistant("I'll look that up.", calls=[PARIS]),
        ["single-call", "text-before-call"],
        thinking=False,
        notes="Thinking off: the prompt already holds <think></think>, so the output has no think tags.",
    ),
    Case("thinking-off-no-call", assistant("Hello! How can I help?"), ["no-call"], thinking=False),
    Case(
        "empty-arguments",
        assistant(reasoning="I need the time.", calls=[call("get_time", {})]),
        ["single-call", "empty-arguments", *R],
    ),
    echo(
        "empty-string-value",
        "",
        ["x-empty-string"],
        'An empty string is an empty line between the parameter tags. It must come back as "", not be dropped.',
    ),
    Case(
        "typed-values",
        assistant(
            reasoning="Compute it.",
            calls=[
                call(
                    "calculate",
                    {"x": -3, "y": 2.5, "tolerance": 1e-05, "exact": True, "limit": None, "values": [0, -0.5, 1e21]},
                )
            ],
        ),
        ["single-call", "numeric-arguments", *R],
        notes="Values that are not strings are JSON text; the tool schema gives their type.",
    ),
    Case(
        "numeric-looking-strings",
        assistant(
            reasoning="Look up the order.", calls=[call("lookup_order", {"order_id": "79110", "reference": "007"})]
        ),
        ["single-call", "numeric-arguments", "x-schema-coercion", *R],
        schema_typed=True,
        notes="Both parameters are strings in the schema, so 79110 must stay a string.",
    ),
    echo(
        "null-string-value",
        "null",
        ["x-schema-coercion"],
        "The parameter is a string in the schema, so this is the text null, not JSON null.",
        schema_typed=True,
    ),
    echo(
        "json-string-value",
        '{"a": 1, "b": [true, null]}',
        ["x-schema-coercion", "string-escapes"],
        "JSON text in a string parameter must stay a string.",
        schema_typed=True,
    ),
    Case(
        "nested-json",
        assistant(
            reasoning="Create the event.",
            calls=[
                call(
                    "create_event",
                    {
                        "title": "Design review",
                        "when": {"start": "2027-02-01T09:00:00Z", "end": "2027-02-01T10:00:00Z"},
                        "attendees": [
                            {"name": "Ana", "optional": False},
                            {"name": "Bo", "optional": True, "roles": ["notes"]},
                        ],
                    },
                )
            ],
        ),
        ["single-call", "nested-json", *R],
    ),
    echo("unicode-emoji", "こんにちは 🌸 مرحبا — naïve café 👩‍💻", ["unicode"], "Includes a joined emoji sequence."),
    echo(
        "whitespace-in-string",
        "  two  spaces \n\n",
        ["x-whitespace-in-string"],
        "Only one newline on each side of a value is markup. The rest of the whitespace is part of the value.",
    ),
    echo(
        "crlf-in-string",
        "first\r\nsecond\r\n\r\nlast",
        ["x-crlf"],
        "The encoder writes the value unchanged and the vendor's id parser returns it unchanged, so CRLF is part of "
        "the value. The vendor's own SGLang detector turns it into LF, which changes what the model wrote.",
    ),
    Case(
        "multiline-code",
        assistant(reasoning="Save the script.", calls=[call("write_file", {"path": "a<b>.py", "content": CODE})]),
        ["single-call", "string-escapes", *R],
        notes="String values are raw text: quotes, backslashes, <, >, & and tabs are not escaped.",
    ),
    Case(
        "long-arguments",
        assistant(reasoning="Write it.", calls=[call("write_file", {"path": "notes/sample.txt", "content": LONG})]),
        ["single-call", "long-arguments", "unicode", *R],
    ),
    echo(
        "marker-tool-call-tags-in-value",
        "Wrap it in <tool_call> and </tool_call>, after </think>.",
        ["marker-in-arguments"],
        f"The value quotes control tags; {SPELLED}.",
    ),
    echo(
        "marker-close-parameter-in-value",
        "Close it with </parameter> and then go on.",
        ["marker-in-arguments"],
        "A </parameter> in the middle of a line does not end the value: the closing tag stands on its own line.",
    ),
    echo(
        "marker-open-parameter-in-value",
        "x<parameter=y>z",
        ["marker-in-arguments"],
        "The value from https://github.com/vllm-project/vllm/issues/74802, where a parser returned an extra "
        "argument y. A <parameter= in the middle of a line opens nothing.",
    ),
    echo(
        "marker-close-function-in-value",
        "xml = '</function>'\nprint(xml)",
        ["marker-in-arguments"],
        "A </function> in the middle of a line does not end the call.",
    ),
    echo(
        "marker-call-end-in-value",
        "Example: </function>\n</tool_call> ends the example.",
        ["marker-in-arguments"],
        "The value from https://github.com/sgl-project/sglang/issues/57231. The quoted </tool_call> is ordinary "
        "tokens and the quoted </function> is not at the start of a line, so neither ends the call.",
    ),
    Case(
        "quoted-call-in-content",
        assistant(f"A call looks like this:\n\n```\n{QUOTED_CALL}\n```", "They want an example, not a call."),
        ["no-call", "x-quoted-markup", *R],
        notes=f"The answer quotes a whole call; {SPELLED}. So there is no call. The problem is reported in "
        "https://github.com/sgl-project/sglang/issues/57895. Text alone cannot show the difference; the token ids do.",
    ),
    Case(
        "bare-function-in-content",
        assistant(
            "Write <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function> inside the tags.",
            "They want to know the syntax.",
        ),
        ["no-call", "x-quoted-markup", *R],
        notes="There is no <tool_call>, so this is content. Qwen3 parsers often accept a bare <function=; the vendor's "
        "Qwen4 parser does not.",
    ),
    Case(
        "think-close-in-reasoning",
        assistant("It has 3 characters.", 'The string is "</think>abc". Count only abc: a, b, c.'),
        ["no-call", "x-quoted-markup", *R],
        notes=f"The reasoning quotes </think>; {SPELLED}. It ends at the control token. The problem is reported in "
        "https://github.com/sgl-project/sglang/issues/56330.",
    ),
    Case(
        "tool-call-tag-in-reasoning",
        assistant(reasoning="I should open a <tool_call> block now and name the city.", calls=[PARIS]),
        ["single-call", "x-quoted-markup", *R],
        notes=f"The reasoning mentions <tool_call>; {SPELLED}. Only the control token after </think> opens a call.",
    ),
    Case(
        "multi-turn-after-tool-result",
        assistant(reasoning="It is 20C. Now the café search.", calls=[call("search", {"query": "café Zürich"})]),
        ["single-call", "multi-turn", "unicode", *R],
        user="Weather in Zürich, then find a café there.",
        history=[
            assistant(reasoning="First, the weather.", calls=[call("get_weather", {"city": "Zürich"}, "call_0")]),
            {"role": "tool", "tool_call_id": "call_0", "content": '{"temp": 20}'},
        ],
    ),
]

ACCEPT_ALL = ["no_tool_calls", "content_passthrough", "exception"]


def render_case(v: Vendor, case: Case) -> Rendered:
    r = render(
        v.tok,
        [{"role": "user", "content": case.user}, *case.history],
        case.msg,
        tools=TOOLS,
        stop_ids=v.stop_ids,
        template_kwargs={"enable_thinking": case.thinking},
    )
    if r.generation_prompt != (THINK_ON if case.thinking else THINK_OFF):
        raise AssertionError(f"{case.name}: unexpected generation prompt {r.generation_prompt!r}")
    expected, got = expected_from(case.msg), v.reference(r.output_token_ids, case.thinking)
    if case.schema_typed:
        got["tool_calls"] = v.typed_calls(r.raw_output, TOOLS)
    if got != expected:
        raise AssertionError(f"{case.name}: the vendor's parser disagrees:\n{got}\n!=\n{expected}")
    return r


def record(name: str, r_raw: str, ids: list[int], thinking: bool, **kw: Any) -> dict[str, Any]:
    kw = {"tools": TOOLS, **kw}
    return Record(
        id=f"{SLUG}/{name}",
        family=SLUG,
        models=MODELS,
        raw_output=r_raw,
        output_token_ids=ids,
        tokenizer=TOKENIZER_PIN,
        generation_prompt=None if thinking else THINK_OFF,
        thinking=thinking,
        **kw,
    ).to_dict()


def build_truncated(v: Vendor, renders: dict[str, Rendered]) -> list[dict[str, Any]]:
    """Token-prefix cuts of renders: what ``max_tokens`` produces."""
    out: list[dict[str, Any]] = []

    def cut(name: str, source: str, marker: str, tags: list[str], note: str, occurrence: int = 1, **kw: Any) -> str:
        raw, ids = cut_before(renders[source], v.tok, marker, occurrence)
        notes = f"Token prefix of {SLUG}/{source}. {note}".strip()
        out.append(
            record(name, raw, ids, True, provenance=v.provenance, tags=["truncated", *R, *tags], notes=notes, **kw)
        )
        return raw

    def error(reason: str) -> dict[str, Any]:
        return {"expected_error": {"reason": reason, "accept": ACCEPT_ALL}}

    want = {"content": None, "reasoning_content": "The user wants the current weather", "tool_calls": []}
    raw = cut("truncated-in-reasoning", "single-call", " in Paris", [], "Cut before </think>: the text is reasoning.",
              expected=want)  # fmt: skip
    assert raw == want["reasoning_content"]
    raw = cut(
        "truncated-after-tool-call-open",
        "single-call",
        "<function=",
        [],
        "",
        **error("max_tokens hit right after <tool_call>, before the function name."),
    )
    assert raw.endswith("<tool_call>\n")
    raw = cut(
        "truncated-in-parameter-value",
        "multiline-code",
        "if a < b",
        [],
        "The cut file content must not be returned as a call.",
        **error("max_tokens hit inside the content value; the call never closes."),
    )
    assert raw.endswith("<parameter=content>\n#!/usr/bin/env python3\n"), raw
    raw = cut(
        "truncated-before-close-tool-call",
        "single-call",
        "</tool_call>",
        [],
        "The call's own close is </tool_call>, so without it the call is unfinished.",
        **error("max_tokens hit after </function>, before the outer close </tool_call>."),
    )
    assert raw.endswith("</function>\n")
    first = expected_from(next(c for c in CASES if c.name == "parallel-two-calls").msg)
    first["tool_calls"] = first["tool_calls"][:1]
    cut(
        "truncated-second-parallel-call",
        "parallel-two-calls",
        "<parameter=filters>",
        ["parallel-calls", "unicode"],
        "The first call is closed, so it is kept. The unfinished second call is not returned, and its text is not "
        "content (docs/formats/recovery.md section 2).",
        expected=first,
    )
    return out


def build_imported(v: Vendor) -> list[dict[str, Any]]:
    out = []
    for item in imported.ITEMS:
        ids = encode_raw(v.tok, item.raw)
        agrees = v.reference(ids, item.thinking) == item.expected()
        if agrees != item.vendor_agrees:
            raise AssertionError(
                f"{item.name}: vendor_agrees={item.vendor_agrees}, got {v.reference(ids, item.thinking)}"
            )
        out.append(
            record(
                item.name,
                item.raw,
                ids,
                item.thinking,
                provenance=item.provenance,
                tools=item.tools,
                expected=item.expected(),
                tags=item.tags,
                notes=f"{item.notes} output_token_ids: the tokenizer's encoding of raw_output.",
            )
        )
    return out


def family_json(v: Vendor) -> dict[str, Any]:
    return {
        "slug": SLUG,
        "name": "Qwen4",
        "spec_version": "0.2",
        "has_reasoning": True,
        "markers": [
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
            "<think>",
            "</think>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
        ],
        "reference_models": [
            {
                "repo": REPO,
                "revision": REVISION,
                "variant": "qwen4",
                "default_generation_prompt": THINK_ON,
                "stop_tokens": [v.tok.decode([i]) for i in v.stop_ids],
                "tokenizer_mode": "hf",
            }
        ],
        "format_notes": f"docs/formats/{SLUG}.md",
        "notes": "The Qwen3-Coder call markup with no newline around the think block, the content or the calls. There "
        "is no Jinja template at the repo root: encoding_qwen4.py is the official renderer. It encodes quoted tags "
        "as ordinary tokens, so only output_token_ids tell a quoted tag from a real one. The tokenizer is "
        "tiktoken-based and needs trust_remote_code. Generator: scripts/fixtures/qwen4/build.py.",
    }


def main() -> None:
    v = Vendor()
    renders = {c.name: render_case(v, c) for c in CASES}
    rendered = [
        record(
            c.name,
            renders[c.name].raw_output,
            renders[c.name].output_token_ids,
            c.thinking,
            provenance=v.provenance,
            expected=expected_from(c.msg),
            tags=c.tags,
            notes=c.notes,
        )
        for c in CASES
    ]
    files = {"rendered": rendered, "truncated": build_truncated(v, renders), "imported": build_imported(v)}
    validate_records([rec for records in files.values() for rec in records])
    for name, records in files.items():
        write_jsonl(OUT / f"{name}.jsonl", records)
    (OUT / "family.json").write_text(json.dumps(family_json(v), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
