"""Classify every failing case of this results snapshot into findings; writes triage.jsonl.

Run from the repo root:  python3 results/2026-11-15/triage.py
Each failing case is assigned to the first finding whose selector matches, so the
order below matters: policy / not-a-bug categories first, then engine findings,
then a per-engine catch-all labelled ``untriaged_discrepancy``.
"""
import ast
import collections
import glob
import gzip
import json
import re
from pathlib import Path

SNAP = str(Path(__file__).resolve().parent)
ROOT = Path(__file__).resolve().parents[2]
FX = {}
for f in glob.glob(str(ROOT / "fixtures" / "*" / "*.jsonl")):
    for l in open(f):
        d = json.loads(l); FX[d["id"]] = d

runs = {}
for f in sorted(glob.glob(f"{SNAP}/*.json.gz")):
    with gzip.open(f, "rt") as fh:
        d = json.loads(fh.read())
    runs[d["engine"]["name"]] = d
    # Strategies this engine never produces (run.synthetic_strategies) never count.
    syn = set(d["run"].get("synthetic_strategies") or ())
    for c in d["cases"]:
        c["_synthetic"] = syn

def fails(c):
    out = collections.defaultdict(set)
    for r in c["checks"]:
        if r["status"] == "fail" and not r["strategy"].startswith("char") and r["strategy"] not in c["_synthetic"]:
            out[r["check"]].add(r["strategy"])
    return out

def strat_fail(c):
    s = set()
    for k, v in fails(c).items():
        s |= v
    return s

def model(fid): return FX[fid]["models"][0]
def tags(fid): return set(FX[fid]["tags"])
def is_err(fid): return "expected_error" in FX[fid]

def returned_calls(c):
    return any(r["check"] == "expected_error" and r["status"] == "fail" and "returned" in (r["detail"] or "") for r in c["checks"])

def _call_lists(c, strategy=None):
    """(expected, got) tool-call name lists from failing expected_match details."""
    for r in c["checks"]:
        if r["check"] != "expected_match" or r["status"] != "fail" or (strategy and r["strategy"] != strategy):
            continue
        m = re.search(r"tool_calls: expected (\[[^\]]*\]), got (\[[^\]]*\])", r["detail"] or "")
        if m:
            yield ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))

def extra_calls(c):
    """Some mode returned more calls than the fixture expects: the unfinished call came back."""
    return any(len(got) > len(exp) for exp, got in _call_lists(c))

def drops_complete_call(c):
    """Non-streaming returned no call (or raised) where the fixture expects the calls completed before the cut."""
    if any(exp and not got for exp, got in _call_lists(c, "nonstream")):
        return True
    return any(r["check"] == "expected_match" and r["status"] == "fail" and r["strategy"] == "nonstream"
               and (r["detail"] or "").startswith("parser raised") for r in c["checks"])

def only_one_special(c):
    s = strat_fail(c) - {"*"}
    return bool(s) and s <= {"one", "special"}

def nonstream_ok(c):
    return "nonstream" not in strat_fail(c)

def marker(fid):
    if "stop-at-open-marker" in fid:
        return False
    return bool({"marker-in-arguments", "marker-in-reasoning"} & tags(fid)) or "marker" in fid or "token-in-arguments" in fid

NOT_GENERATED_CALL_ID = {"mistral/llamacpp-v11-call-id", "mistral/llamacpp-v11-call-id-parallel"}
INTERIOR_STOP = {"gpt-oss/vllm-sequential-calls", "gpt-oss/vllm-call-then-final"}
CONTESTED = {"deepseek/sglang-v4-self-closing-invoke"}
NO_NEWLINE = {"qwen3-hermes/vllm-no-newlines-no-spaces", "qwen3-hermes/vllm-text-then-call-no-separator", "qwen3-hermes/vllm-two-calls-no-separator", "qwen3-hermes/vllm-content-and-call-single-chunk", "qwen3-hermes/sglang-text-before-call-with-space"}
HISTORY_TEXT_AFTER = {"gemma4/text-after-call", "gemma4/text-after-call-thinking", "glm/glm45-ollama-content-after-call"}

# (id, engine, classification, summary, upstream, direct_repro, notes, selector)
F = []
DROPS_COMPLETE_CALL = ("Output cut by max_tokens after a complete call: non-streaming drops the complete call too, returning the text (markers included) as content or raising. Recovery contract section 2: a call closed by its own end marker is complete and must be kept, even when the enclosing list or section never closes.")

TAIL_AS_CONTENT = ("Output cut by max_tokens after a complete call: non-streaming keeps the complete call but returns the unfinished tail (markers included) as content. Recovery contract section 2: when a complete call is kept, the tail is not content.")

def tail_as_content(c):
    return any(r["check"] == "expected_match" and r["status"] == "fail" and r["strategy"] == "nonstream"
               and (r["detail"] or "").startswith("content:") and "tool_calls" not in (r["detail"] or "")
               for r in c["checks"])

def drops_finding(eng):
    # Placed just before each engine's catch-all, so a more specific root cause wins.
    finding(f"{eng}-truncated-drops-complete-call", eng, "engine_bug", DROPS_COMPLETE_CALL,
            lambda c, fid: "truncated" in tags(fid) and not is_err(fid) and drops_complete_call(c))
    finding(f"{eng}-truncated-tail-as-content", eng, "engine_bug", TAIL_AS_CONTENT,
            lambda c, fid: "truncated" in tags(fid) and not is_err(fid) and tail_as_content(c))

def finding(fid, engine, cls, summary, sel, upstream=None, direct=None, notes=None):
    F.append(dict(id=fid, engine=engine, classification=cls, summary=summary, upstream=upstream, direct_repro=direct,
                  notes=notes, sel=sel))

# ---- not bugs / policy (checked first) ----
for eng in runs:
    finding(f"{eng}-truncated-call-returned", eng, "truncation_policy",
            "Output cut by max_tokens inside a call comes back as a (partial) tool call. Fails by the spec's truncation policy (spec/README.md), not a mis-parse of complete output.",
            lambda c, fid: ("truncated" in tags(fid) or "truncated" in fid) and (not is_err(fid) or returned_calls(c)) and ("second-parallel" in fid or returned_calls(c) or (not is_err(fid) and extra_calls(c) and fid != "mistral/v13think-stop-at-open-marker")))
    if eng != "llamacpp":  # llama.cpp rejects both shapes the same way: see llamacpp-mistral-bos-rejects-calls
        finding(f"{eng}-call-id-format-unverified", eng, "format_unverified",
                "Mistral v11 [CALL_ID] outputs come from llama.cpp's tests. mistral-common's generation grammar has no [CALL_ID], but it only constrains guided decoding, and llama.cpp's tests assume the model emits it. Which form Mistral-Small-3.2 generates freely is unverified until a recorded generation settles it; not counted as a bug either way.",
                lambda c, fid: fid in NOT_GENERATED_CALL_ID)
    finding(f"{eng}-contested-format", eng, "contested_fixture",
            "DSML self-closing invoke: SGLang says the model emits it, DeepSeek's encoder never does and its parser rejects it.",
            lambda c, fid: fid in CONTESTED)
    finding(f"{eng}-history-render-text-after-call", eng, "uncertain_history_render",
            "Text after a call exists only in a history render (or an Ollama test); whether the model generates it is unverified, so dropping it is not counted as a bug.",
            lambda c, fid: fid in HISTORY_TEXT_AFTER)
for eng in ("llamacpp", "ollama"):
    finding(f"{eng}-interior-stop-token", eng, "not_applicable_stop_applied",
            "Fixture has an interior <|call|> that only reaches a parser when the stop token is ignored (vLLM #50690). llama-server stops at it, so only the first call is produced.",
            lambda c, fid: fid in INTERIOR_STOP)
finding("vllm-kimi-drops-text-after-section", "vllm", "intended_engine_behaviour",
        "kimi_k2 drops text after <|tool_calls_section_end|>; vLLM's own test asserts this. The fixture keeps it as content.",
        lambda c, fid: fid == "kimi/k2i-vllm-content-after-tool-section")
finding("vllm-gemma4-lenient-no-brace", "vllm", "intended_engine_behaviour",
        "gemma4 returns a call named 'bad_func no brace' for a call without an argument object; vLLM's own test asserts this leniency.",
        lambda c, fid: fid == "gemma4/vllm-malformed-no-brace")
for eng in runs:
    finding(f"{eng}-hermes-no-newline-variant", eng, "not_generated_by_model",
            "'<tool_call>{...}' without the newline Qwen3's official template always emits (a hermes-format engine-test variant). SGLang's qwen25 detector and llama.cpp's template-derived parser require the newline; not counted as a bug for Qwen3.",
            lambda c, fid: fid in NO_NEWLINE)
# SGLang cases moved out of sglang-other (#24). Re-run at aa13524 with SGLang 0.5.20 (macOS arm64,
# 2026-12-21): observed parses and check details identical to this snapshot's for all 14 fixtures.
finding("sglang-glm47-newline-variant", "sglang", "strict_grammar_variant",
        "GLM-4.7 call in GLM-4.5's newline layout ('<tool_call>get_weather\\n<arg_key>…'), a vLLM test string that GLM-4.7's template never renders. glm47 non-streaming keeps the newline in the name, skips the call as an unknown tool and returns nothing at all; streaming strips the name and parses the call.",
        lambda c, fid: fid == "glm/glm47-vllm-args-with-newlines",
        notes="SGLang 0.5.20 sglang/srt/function_call/glm47_moe_detector.py: detect_and_parse takes func_detail_regex group 1 unstripped (L388), here 'get_weather\\n', and parse_base_json skips a name that is not an offered tool; the streaming path strips it (_extract_match_groups, L540). docs/formats/glm.md: GLM-4.7 renders the compact layout. The same fixture on llama.cpp is llamacpp-strict-grammar-variants. Not counted as a bug, but the variant is lost silently in non-streaming, not rejected as content.")
finding("sglang-mistral-v3-no-space-variant", "sglang", "strict_grammar_variant",
        "Mistral v3 '[TOOL_CALLS][{…}]' without the space Mistral-7B-v0.3's tokenizer renders ('[TOOL_CALLS]▁['), a vLLM test string. SGLang's mistral detector only takes '[TOOL_CALLS] [' as the JSON-array opener, so no call is found, and every mode returns nothing at all.",
        lambda c, fid: fid == "mistral/vllm-v3-no-space",
        notes="SGLang 0.5.20 sglang/srt/function_call/mistral_detector.py: bot_token is '[TOOL_CALLS] [' (L38). Without the space detect_and_parse tries the compact [TOOL_CALLS]name[ARGS] form, finds no call and returns only the text before [TOOL_CALLS], which is empty here. The same JSON with the space parses (direct check against the 0.5.20 API). docs/formats/mistral.md: the tekken (Mistral-Nemo) rendering has no space; no fixture covers Mistral-Nemo, so whether SGLang loses its calls the same way is untested here.")
finding("sglang-ministral3-reasoning-parser-not-selected", "sglang", "harness_config",
        "Harness, not engine: the SGLang adapter's parser map gives Ministral-3-14B-Reasoning no reasoning parser, so '[THINK]…[/THINK]' reached the mistral tool parser as content. With --reasoning-parser mistral both fixtures pass in every mode (only reasoning-call was checked on 0.5.20, see the notes).",
        lambda c, fid: fid in {"mistral/llamacpp-ministral3-reasoning-call", "mistral/llamacpp-ministral3-marker-in-reasoning"},
        notes="src/canitoolcall/adapters/sglang.py at aa13524 maps Magistral, Mistral-Medium-3.5 and Mistral-Small-4 to reasoning parser mistral and every other Mistral model to none; the vLLM adapter also maps Ministral-3-*-Reasoning to mistral. SGLang's own template detection picked no reasoning parser either (parser_config.auto_detected), and the run recorded 'thinking=True not applied'. reasoning-call: confirmed by re-running at aa13524 on SGLang 0.5.20 with a ParserRule('Ministral-3-14B-Reasoning', 'mistral', 'mistral') added: pass in non-streaming and all eight stream strategies. The recorded stream outputs ('[THINK' without its ']', the call lost in one delta) come from the mistral tool parser handling that text as content and are not evidence for this fixture. mistral/llamacpp-ministral3-marker-in-reasoning was filed under sglang-marker-text-in-arguments until 2027-01-01. Its recorded parser_config also has no reasoning parser, so the [TOOL_CALLS] text inside [THINK] reached the tool parser. With the adapter rule from #105 it passes on SGLang 1.0.0 and 1.0.1. It was not re-run on 0.5.20 with that rule.")

# ---- genuine engine bugs ----
finding("vllm-deepseek-v3-stream-split", "vllm", "engine_bug",
        "deepseek_v3/deepseek_v31 streaming loses the whole call (or its preceding content) when a delta carries more than one structural token, e.g. the whole output in one delta or special-token-boundary deltas; non-streaming is correct.",
        lambda c, fid: c["family"] == "deepseek" and re.search(r"DeepSeek-V3(\.1)?(-0324)?$|DeepSeek-V3$", model(fid)) and nonstream_ok(c) and not marker(fid) and not is_err(fid))
finding("vllm-llama3-json-one-delta", "vllm", "engine_bug_known_upstream",
        "llama3_json drops the call when the whole call arrives in one streaming delta.",
        lambda c, fid: c["family"] == "llama" and only_one_special(c), upstream="https://github.com/vllm-project/vllm/issues/48294")
finding("vllm-llama3-json-content-swallowed", "vllm", "engine_bug",
        "llama3_json streaming swallows content that starts with '{' but is not a call (a JSON answer, '{}'), and loses empty arguments; non-streaming returns it as content.",
        lambda c, fid: c["family"] == "llama" and nonstream_ok(c) and not only_one_special(c))
finding("vllm-gemma4-untyped-nested-strings", "vllm", "engine_bug",
        "gemma4 returns numbers/booleans/null nested in objects or arrays that the tool schema does not type as strings (25 -> \"25\", true -> \"true\"). Gemma marks strings with <|\"|>, so this loses the emitted type; vLLM's tests assert string output for schema-less values (design choice). SGLang and Ollama keep the types.",
        lambda c, fid: c["family"] == "gemma4" and fid in {"gemma4/nested-objects-and-arrays", "gemma4/edge-values-key-with-space", "gemma4/sglang-nested-array-with-spaces", "gemma4/sglang-nested-object", "gemma4/multi-turn-second-call", "gemma4/parallel-two-calls-thinking", "gemma4/bug-ollama-18390-key-with-spaces"},
        direct="repro/vllm_gemma4_nested_numbers.py")
finding("vllm-gemma4-text-around-call", "vllm", "engine_bug",
        "gemma4 drops content that follows a call (SGLang's engine test expects it as content).",
        lambda c, fid: fid == "gemma4/sglang-text-around-call")
finding("vllm-marker-text-in-arguments", "vllm", "engine_bug",
        "Format-marker text inside an argument string or reasoning (e.g. '</tool_call>', '<arg_key>', '[TOOL_CALLS]', '</function>') truncates the argument, splits it into phantom calls, or turns the whole call into content (hermes, glm45/glm47, kimi_k2, kimi_k3, gemma4, llama3_json, mistral, qwen3_coder, deepseek_v31).",
        lambda c, fid: marker(fid) or fid in {"kimi/k26-marker-terminator-in-string", "kimi/k3-control-marker-text-in-value", "mistral/llamacpp-ministral3-marker-in-reasoning"},
        direct="repro/vllm_hermes_marker_in_arguments.py")
finding("vllm-kimi-k3-truncated-reasoning-as-content", "vllm", "engine_bug_known_upstream",
        "kimi_k3 non-streaming returns unterminated reasoning (think channel opened by the prompt) as content; streaming returns it as reasoning.",
        lambda c, fid: fid in {"kimi/k3-truncated-in-reasoning", "kimi/k3-bug-truncated-reasoning-recorded"},
        upstream="https://github.com/vllm-project/vllm/issues/57353")
finding("vllm-kimi-k3-response-only", "vllm", "engine_bug_known_upstream",
        "kimi_k3 streaming puts a response-only completion (thinking disabled) into reasoning_content with the XTML markup leaked.",
        lambda c, fid: fid == "kimi/k3-bug-response-only-completion",
        upstream="https://github.com/vllm-project/vllm/issues/57688")
finding("vllm-llama4-pythonic-underscore", "vllm", "engine_bug_known_upstream",
        "llama4_pythonic non-streaming rejects an argument name starting with '_' and returns the call as content; streaming parses it.",
        lambda c, fid: fid == "llama/l4-bug-leading-underscore-identifier", upstream="https://github.com/vllm-project/vllm/issues/56840")
finding("vllm-llama3-text-before-python-tag", "vllm", "engine_bug",
        "llama3_json non-streaming drops text before <|python_tag|> (SGLang's test keeps it as content); streaming returns the text and the call JSON as content with no tool call.",
        lambda c, fid: fid == "llama/l3-sglang-text-before-python-tag")
finding("vllm-hermes-stream-incomplete-json", "vllm", "engine_bug",
        "hermes streaming returns a call for '<tool_call>' JSON missing its closing brace and </tool_call>; non-streaming (as vLLM's test asserts) returns no call.",
        lambda c, fid: fid == "qwen3-hermes/vllm-invalid-json-missing-brace")
finding("vllm-missing-close-drops-argument", "vllm", "engine_bug_known_upstream",
        "A missing closing tag before the call end drops the last argument (glm47 without the last </arg_value>; qwen3_coder without </parameter> gives {}).",
        lambda c, fid: fid in {"glm/glm47-missing-last-close-arg-value", "qwen3-xml/bug-missing-close-parameter-before-function"},
        upstream="https://github.com/vllm-project/vllm/issues/57699",
        notes="GLM part: vllm#57826's thread (2026-09-23) says it was already fixed on main by #45701 (merged 2026-06-16, before v0.30.0), but vLLM 0.30.0 still drops the value: vllm/parser/glm47_moe.py L56-66 gates _PARTIAL_ARG_RE behind 'if partial:', and Glm47MoeModelToolParser.extract_tool_calls returns {\"city\": \"Berlin\"} without unit. Settle the conflicting comment before reporting. The glm fixture's raw_output is derived (tag x-derived), not quoted from the issue.")
finding("vllm-qwen3-coder-text-after-call", "vllm", "engine_bug_known_upstream",
        "qwen3_coder drops text after a call.", lambda c, fid: fid == "qwen3-xml/bug-coder-text-after-call",
        upstream="https://github.com/vllm-project/vllm/issues/56263",
        notes="vllm#56263 reports this class (non-streaming drops post-tool-call text) for deepseekv3 and hermes; qwen3_coder is not named there, so add it as a comment. The fixture comes from the same bug in SGLang (sgl-project/sglang#40739).")
finding("vllm-harmony-header-leaks", "vllm", "engine_bug",
        "gpt-oss: output cut inside a call header leaks the header markup into content; a stray 'commentary to=assistant' header yields a call named 'assistant<|channel|>analysis'.",
        lambda c, fid: fid in {"gpt-oss/harmony-truncated-in-header", "gpt-oss/llamacpp-stray-commentary-header"})
# ---- vLLM malformed/truncated output, judged by docs/formats/recovery.md (issue #36) ----
# Retired with the 2026-11-15 snapshot: vllm-harmony-recovery-newline and vllm-malformed-content-recovery-contract.
# Their fixtures differ between modes only in recovered text, which section 3 scores soft_pass, so they no longer fail.
finding("vllm-mistral-truncated-empty-call", "vllm", "truncation_policy",
        "mistral: a truncated call opener leaves an empty streaming call; non-streaming returns no call.",
        lambda c, fid: fid == "mistral/v13think-stop-at-open-marker",
        notes="Generation ends immediately after [TOOL_CALLS], with no call name or arguments. Non-streaming preserves the preceding text/reasoning with no call; all eight tested stream chunkings leave one empty-name, empty-argument call as the adapter accumulates parser events. The fixture is tagged truncated: this is a partial-call outcome on cut-off output, not a mis-parse of a complete call. The earlier replay generated no new model output and executed no tools.")
finding("vllm-harmony-malformed-header-rejection", "vllm", "engine_bug",
        "gpt-oss: a garbled commentary header raises HarmonyError in every mode and fails the whole turn. Rejected, not corrupted: no wrong call is returned, but the complete analysis message after the header is lost.",
        lambda c, fid: fid == "gpt-oss/bug-garbled-channel-commentary-question",
        notes="Recovery contract section 4: a parser exception is a parse outcome, and this fixture does not accept exception, because its source (llama.cpp#27720) reports the failed turn as the harm. The same input on llama.cpp is llamacpp-garbled-harmony-channel. Not reported to vLLM.")
finding("vllm-deepseek-v3-malformed-call-fragments", "vllm", "engine_bug",
        "deepseek_v3: JSON arguments missing their closing brace come back as a get_weather call with invalid arguments (non-streaming and some stream groupings) or as shorter fragments, depending on the split. A wrong value, not a rejection.",
        lambda c, fid: fid == "deepseek/vllm-v3-malformed-missing-brace",
        notes="Recovery contract section 1: the extent is not recoverable (the call's own JSON is unclosed), so the fixture accepts only no call; returning a call with invalid arguments is a wrong value. vLLM's own test (tests/tool_parsers/test_deepseekv3_tool_parser.py at ced6857) has this exact input and marks non-streaming test_malformed_input xfail.")
drops_finding("vllm")
finding("vllm-stream-nonstream-other", "vllm", "untriaged_discrepancy",
        "Other streaming/non-streaming disagreements on malformed or unusual output (content whitespace, content kept vs dropped).",
        lambda c, fid: True)

# ---- genuine engine bugs: SGLang ----
finding("sglang-one-delta-args-lost", "sglang", "engine_bug",
        "Streaming loses arguments (''/'{}'), later parallel calls or preceding content only when a delta carries a whole call or several structural tokens (one delta, special-token-boundary deltas); per-token and small random deltas and non-streaming are correct (qwen25, deepseekv3, deepseekv31, glm45/glm47, llama3, mistral).",
        lambda c, fid: nonstream_ok(c) and only_one_special(c) and not marker(fid),
        direct="repro/sglang_qwen25_one_delta.py")
finding("sglang-stream-split-loss", "sglang", "engine_bug",
        "Streaming loses arguments, parallel calls or content for multi-token deltas beyond the single-delta case (random 1-8 token groups also fail); non-streaming is correct (qwen25, deepseekv3/v31, llama3, mistral, gemma4, glm45).",
        lambda c, fid: nonstream_ok(c) and not marker(fid) and c["family"] != "gpt-oss")
finding("sglang-gpt-oss-role-header-recipient", "sglang", "engine_bug",
        "ONE gap, many fixtures: the gpt-oss detector does not recognise a recipient in the role header ('<|start|>assistant to=functions.X<|channel|>commentary'), which the Harmony spec allows ('The recipient might be defined in the role or channel section of the header', docs/format.md) and which openai-harmony and the HF template render for history. Generations put the recipient after the channel, which SGLang parses. Every fixture here is tagged x-recipient-in-role; count it as one finding.",
        lambda c, fid: c["family"] == "gpt-oss" and "x-recipient-in-role" in tags(fid),
        notes="Most of these fixtures are history renders (openai-harmony 0.0.8, the HF template). Severity depends on whether any real client or model sends this form to the parser.")
finding("sglang-gpt-oss-header-forms", "sglang", "engine_bug",
        "gpt-oss detector only recognises '<|start|>assistant<|channel|>commentary to=...<|constrain|>json'. A call as the first message (no '<|start|>assistant' prefix), or no '<|constrain|>json', comes back as content with the markup leaked.",
        lambda c, fid: c["family"] == "gpt-oss")
finding("sglang-glm45-think-leak", "sglang", "engine_bug",
        "glm45 non-streaming reasoning leaks '\\n<think>' into reasoning_content.",
        lambda c, fid: c["family"] == "glm" and "GLM-4.5" in model(fid) and not marker(fid))
finding("sglang-gemma4-values", "sglang", "engine_bug",
        "gemma4: null becomes the string \"null\", keys with spaces / nested objects and arrays are mangled, text after a call is dropped in non-streaming, parallel calls lost in streaming.",
        lambda c, fid: c["family"] == "gemma4")
finding("sglang-dsml-string-values", "sglang", "engine_bug",
        "DeepSeek V3.2/V4 DSML: raw string values lose trailing newlines / are cut at '<' characters.",
        lambda c, fid: fid in {"deepseek/v32-unescaped-string-value", "deepseek/v4-unescaped-string-value"})
finding("sglang-marker-text-in-arguments", "sglang", "engine_bug",
        "Format-marker text inside argument strings or reasoning breaks the parse (qwen25, qwen3_coder, glm47, deepseekv31, kimi_k3, gemma4, llama32).",
        lambda c, fid: marker(fid) or fid in {"kimi/k26-marker-terminator-in-string", "kimi/k3-control-marker-text-in-value"})
finding("sglang-missing-close-corrupts-argument", "sglang", "engine_bug",
        "GLM-4.7 without the last </arg_value> (with </tool_call> present): non-streaming drops the last argument, and one-delta streaming returns it with an unterminated string. A wrong value.",
        lambda c, fid: fid == "glm/glm47-missing-last-close-arg-value",
        notes="Recovery contract section 1: the outer close makes the extent unambiguous, so the value must be recovered. The fixture's raw_output is derived (tag x-derived).")
# #24: the engine findings below hold the rest of what was sglang-other. Source references are to the 0.5.20 wheel.
finding("sglang-llama3-leading-json-deleted", "sglang", "engine_bug_known_upstream",
        "llama3: content that starts with '{' is consumed as call JSON, and when it yields no call (no \"name\", or not an offered tool) the consumed text is not restored. Non-streaming deletes the leading object ('{}' -> no content, '{\"a\": 1} is a dict' -> 'is a dict'); streaming loses the whole message.",
        lambda c, fid: fid in {"llama/l3-vllm-json-without-name-is-content", "llama/l3-bug-leading-json-object-in-content", "llama/l3-bug-empty-json-object-in-content", "llama/l3-json-answer-not-a-call"},
        upstream="https://github.com/sgl-project/sglang/issues/35562",
        notes="Llama32Detector.detect_and_parse (sglang/srt/function_call/llama32_detector.py L53-113) decodes JSON objects from the start of the text, advances safe_idx past each one, and returns only the text after them; parse_base_json skips objects without an offered tool name. sglang#35562 (opened 2026-08-19, against 0.5.17) reports the non-streaming case; this project's comment there (2026-09-26) adds the streaming loss on 0.5.20. SGLang's stale bot closed the issue on 2026-11-26, after this snapshot, without a fix. llama/l3-json-answer-not-a-call is a Llama 3.3 template render of a plain JSON answer. On vLLM the same fixtures are vllm-llama3-json-content-swallowed.")
finding("sglang-pythonic-underscore-identifier", "sglang", "engine_bug",
        "pythonic: the call regex only accepts function and argument names that start with a letter ([a-zA-Z]+\\w*), so '[search(_limit=5)]', a valid Python call, comes back as content in every mode.",
        lambda c, fid: fid == "llama/l4-bug-leading-underscore-identifier",
        notes="PythonicDetector.tool_call_regex (sglang/srt/function_call/pythonic_detector.py L37-40) does not match the input, so detect_and_parse returns it as normal text; the streaming path hands each complete [...] to detect_and_parse, so both modes agree. The same regex matches '[search(limit=5)]' (direct check against the 0.5.20 API). The output is quoted from vllm#56840 (Llama-4-Scout), where vLLM fails in non-streaming only (vllm-llama4-pythonic-underscore). Not reported to SGLang.")
finding("sglang-qwen3-coder-text-after-call", "sglang", "engine_bug_known_upstream",
        "qwen3_coder non-streaming drops text after a call: content is only the text before the first <tool_call> ('before<tool_call>…</tool_call>after' -> 'before'); streaming returns 'beforeafter'.",
        lambda c, fid: fid == "qwen3-xml/bug-coder-text-after-call",
        upstream="https://github.com/sgl-project/sglang/issues/40739",
        notes="Qwen3CoderDetector.detect_and_parse (sglang/srt/function_call/qwen3_coder_detector.py L234-238) sets normal_text = text[:start_idx]. The fixture is the reproduction in sglang#40739 (opened 2026-09-22 against 0.5.20); SGLang's stale bot closed the issue on 2026-11-22, after this snapshot, without a fix. kimi_k2 has the same non-streaming pattern: sglang-kimi-k2-text-after-section.")
finding("sglang-kimi-k2-text-after-section", "sglang", "engine_bug",
        "kimi_k2 non-streaming drops text after <|tool_calls_section_end|>: content is only the text before the section ('Before. ' instead of 'Before.  After tools.'); streaming keeps it.",
        lambda c, fid: fid == "kimi/k2i-vllm-content-after-tool-section",
        notes="KimiK2Detector.detect_and_parse (sglang/srt/function_call/kimik2_detector.py L205) sets content = text[: text.find(bot_token)], the same pattern as sglang-qwen3-coder-text-after-call (sglang#40739 names only qwen3_coder). The fixture is a vLLM engine test whose assertion is the opposite (vLLM drops the text: vllm-kimi-drops-text-after-section), and whether Kimi-K2 generates text after the section is unverified. Counted because SGLang's two modes disagree on the same output. Not reported to SGLang.")
finding("sglang-qwen3-coder-bare-function", "sglang", "engine_bug",
        "qwen3_coder non-streaming finds calls only inside <tool_call>…</tool_call>: a <function=…> block without the opener comes back as content with its markup (and when a wrapped call follows, only that call is returned), while streaming starts a call at '<function=' and parses it.",
        lambda c, fid: fid in {"qwen3-xml/llamacpp-coder-bare-function", "qwen3-xml/llamacpp-coder-bare-function-parallel", "qwen3-xml/bug-coder-missing-tool-call-opener"},
        notes="Qwen3CoderDetector.detect_and_parse (sglang/srt/function_call/qwen3_coder_detector.py L180-181, L187) returns the text unchanged unless '<tool_call>' is present, then reads calls from <tool_call>…</tool_call> matches and keeps the text before the first '<tool_call>' as content; parse_streaming_increment matches '<function=' at its cursor (L278-279). qwen3-xml/bug-coder-missing-tool-call-opener is the Qwen3-Coder output from ollama#18530; the llamacpp-* fixtures are llama.cpp test strings. Streaming leaves the newlines between the markers in content (soft_pass). Not reported to SGLang.")
finding("sglang-mistral-think-text-not-separated", "sglang", "engine_bug",
        "mistral reasoning parser knows only the [THINK]/[/THINK] tokens of v13+ models. Magistral-Small-2506 writes plain-text <think>…</think>, so with thinking on, all of '<think>r</think>c' comes back as reasoning_content, tags included, and content is empty.",
        lambda c, fid: fid == "mistral/vllm-v11-think-text",
        notes="MistralDetector (sglang/srt/parser/reasoning_parser.py L1164-1191) is built with '[THINK]' and '[/THINK]' only; its docstring names Mistral-Small-4 and the [THINK] format. docs/formats/mistral.md: v11 Magistral (2506/2507) used plain-text <think>, and vLLM's mistral parser has a text mode for it. With force_reasoning and no [/THINK], the whole output is reasoning (direct check against the 0.5.20 API; '[THINK]r[/THINK]c' -> ('r', 'c')). SGLang's deepseek-r1 and qwen3 parsers do split '<think>r</think>c', but SGLang documents no reasoning parser for Magistral-Small-2506; the adapter selects mistral for every Magistral model. Not reported to SGLang.")
drops_finding("sglang")
finding("sglang-other", "sglang", "untriaged_discrepancy",
        "Other SGLang discrepancies.",
        lambda c, fid: True)

finding("llamacpp-deepseek-v3-preserved-tokens", "llamacpp", "engine_bug",
        "With the official HF DeepSeek-V3/V3.1 chat template (as embedded in a converted GGUF), the autoparser derives malformed preserved_tokens (multi-token strings such as 'function<｜tool▁sep｜>'), so <｜tool▁sep｜> is never rendered and every call fails with 'does not match the expected peg-native format'.",
        lambda c, fid: c["family"] == "deepseek" and re.search(r"DeepSeek-V3(\.1)?(-0324)?$", model(fid)) is not None,
        notes="Only with the HF template. llama.cpp's own tests (test-chat.cpp L3909-3981) use its rewritten copy models/templates/deepseek-ai-DeepSeek-V3.1.jinja (sha256 d9f5f351..., 3211 bytes vs the HF template's 45690185..., 2779 bytes), with which the parser works (parser_config.template_alternatives records that outcome per fixture). Popular GGUFs (Hub API GET, 2026-09-25): bartowski/deepseek-ai_DeepSeek-V3.1-GGUF@a7ccff77 embeds the HF template (sha256 45690185...); unsloth/DeepSeek-V3.1-GGUF@feb73eff embeds its own modified template (eccaf95e..., 3096 bytes), not tested here. Re-check both before reporting upstream.")
finding("llamacpp-mistral-bos-rejects-calls", "llamacpp", "engine_bug_candidate",
        "CANDIDATE, unconfirmed: Mistral-Small-3.2 (v11) and Mistral-7B-v0.3 (v3) tool calls are rejected ('does not match the expected peg-native format') when the vocab is passed to common_chat_templates_init, as llama-server does; test-chat.cpp (model=nullptr) accepts them for Mistral-Small-3.2 and has no Mistral-7B-v0.3 case. For Mistral-Small-3.2 the trigger is the EOS token, not BOS as the finding's id says: with it, the generated grammar asks for [ARGS] twice. For Mistral-7B-v0.3 neither token matters, and the grammar wants a comma after the arguments. Seen only in the harness, never against a live llama-server, which probably returns correct calls for Mistral-Small-3.2. For v11 it covers both shapes: the id-less mistral-common renders and llama.cpp's own [CALL_ID] test strings fail the same way, so it does not depend on which form the model generates (that is unverified, see *-call-id-format-unverified).",
        lambda c, fid: c["family"] == "mistral" and re.search(r"Mistral-Small-3\.2|Mistral-7B", model(fid)) is not None)
finding("llamacpp-kimi-k3-eog-leak", "llamacpp", "engine_bug",
        "Kimi K3: <|end_of_msg|> is both a preserved token and the end-of-generation token, so llama-server renders it and it leaks into content/reasoning.",
        lambda c, fid: c["family"] == "kimi" and "K3" in model(fid) and not marker(fid) and fid not in {"kimi/k3-control-marker-text-in-value"} and any("end_of_msg" in (r["detail"] or "") for r in c["checks"]))
finding("llamacpp-garbled-harmony-channel", "llamacpp", "engine_bug_known_upstream",
        "gpt-oss generations with a malformed Harmony channel name ('commentary?', '??', 'comment') raise 'does not match the expected peg-native format' and fail the whole turn instead of degrading to content.",
        lambda c, fid: c["family"] == "gpt-oss" and FX[fid]["provenance"]["kind"] == "bug_report" and any("peg-native format" in (r["detail"] or "") for r in c["checks"]),
        upstream="https://github.com/ggml-org/llama.cpp/issues/27720",
        notes="Closed by the maintainer on 2026-08-26 as not feasible to handle ('handling garbage output is not feasible from a parsing perspective'); the reporter's generations came from a client that dropped reasoning_content. Do not re-file; the matrix still shows it because a graceful fallback to content is what the fixtures expect.")
finding("llamacpp-rejects-realistic-output", "llamacpp", "engine_bug",
        "Official-template renders and bug-report outputs raise 'does not match the expected peg-native format' instead of parsing or degrading to content (a plain Llama 3 JSON answer, content that starts with a JSON object, Kimi K3 XTML attribute escaping).",
        lambda c, fid: any("peg-native format" in (r["detail"] or "") for r in c["checks"]) and FX[fid]["provenance"]["kind"] != "engine_test")
finding("llamacpp-strict-grammar-variants", "llamacpp", "strict_grammar_variant",
        "Engine-test variants outside the official template's grammar (other engines' test strings: Kimi K2 id/noise variants, GLM-4.5 newline format, Mistral v3 JSON variants, Llama 3 'arguments' key) raise 'does not match the expected peg-native format'. llama.cpp's parser is derived from the template, so rejecting them is strict rather than wrong; raising instead of returning content is still unfriendly.",
        lambda c, fid: any("peg-native format" in (r["detail"] or "") for r in c["checks"]))
finding("llamacpp-marker-text-in-arguments", "llamacpp", "engine_bug",
        "Format-marker text inside argument strings or reasoning breaks the parse.",
        lambda c, fid: marker(fid))
finding("llamacpp-missing-close-corrupts-argument", "llamacpp", "engine_bug",
        "A missing inner close before the call's end corrupts the call: GLM-4.7 without the last </arg_value> leaks '</tool_call>' into the value, and Qwen3-Coder without </parameter> returns invalid JSON or the next <parameter= inside a value when streaming, while non-streaming passes the whole call through as content (one streaming split also raises 'Invalid diff').",
        lambda c, fid: fid in {"glm/glm47-missing-last-close-arg-value", "qwen3-xml/vllm-coder-missing-close-parameter", "qwen3-xml/bug-missing-close-parameter-before-function"},
        notes="Recovery contract section 1: the outer close or the next <parameter= makes each extent unambiguous, so the value must be recovered. qwen3-xml/bug-missing-close-parameter-before-function is a real Qwen3.8-27B generation (vllm#57699).")
drops_finding("llamacpp")
finding("llamacpp-other", "llamacpp", "untriaged_discrepancy",
        "Other llama.cpp discrepancies (text around Gemma calls, Qwen3-Coder variants, a Kimi K3 tools section cut by max_tokens that non-streaming passes through as content while streaming drops it).",
        lambda c, fid: True)

finding("ollama-gemma4-keys-with-spaces", "ollama", "engine_bug_known_upstream",
        "gemma4: an object key containing spaces drops the whole call.",
        lambda c, fid: fid in {"gemma4/bug-ollama-18390-key-with-spaces", "gemma4/edge-values-key-with-space"},
        upstream="https://github.com/ollama/ollama/issues/18390")
finding("ollama-gemma4-string-placeholder", "ollama", "engine_bug_known_upstream",
        "gemma4: 45 string values followed by a string array drop the call (string-placeholder collision).",
        lambda c, fid: fid == "gemma4/many-strings-then-string-array", upstream="https://github.com/ollama/ollama/issues/18354")
finding("ollama-qwen3coder-int64-clamp", "ollama", "engine_bug_known_upstream",
        "qwen3-coder: a number outside int64 (1e20) is silently converted with Go's int64(f), whose result for out-of-range floats is implementation-defined: it saturates to 9223372036854775807 on arm64 (macOS snapshot) and wraps to -9223372036854775808 on amd64 (Linux CI nightly 36220399447). Either way the argument is corrupted.",
        lambda c, fid: fid == "qwen3-xml/bug-coder-number-outside-int64", upstream="https://github.com/ollama/ollama/issues/18421")
finding("ollama-glm47-trailing-whitespace", "ollama", "engine_bug",
        "glm-4.7: leading/trailing whitespace inside <arg_value> (data, per the template) is stripped ('  two  spaces\\n' -> '  two  spaces').",
        lambda c, fid: fid == "glm/glm47-significant-whitespace")
finding("ollama-marker-text-in-arguments", "ollama", "engine_bug",
        "Format-marker text inside argument strings raises or leaks into content (gemma4, glm-4.7, qwen3, qwen3-coder XML parser, harmony).",
        lambda c, fid: marker(fid) or "tool-call-token-in-arguments" in fid)
finding("ollama-missing-close-rejected", "ollama", "engine_bug",
        "qwen3-coder: a <parameter> left unclosed before </function> raises 'XML syntax error … element <parameter> closed by </function>' and fails the turn. Rejected, not corrupted.",
        lambda c, fid: fid in {"qwen3-xml/vllm-coder-missing-close-parameter", "qwen3-xml/bug-missing-close-parameter-before-function"},
        notes="Recovery contract section 1: the extent is unambiguous, so the value must be recovered; a clean rejection is the lesser fail. The GLM-4.7 equivalent passes at 7af3931 and regresses with ollama#18663 (#37).")
finding("ollama-malformed-json-raises", "ollama", "engine_bug",
        "Malformed JSON inside <tool_call> tags raises 'failed to parse JSON' instead of returning no call or the text as content.",
        lambda c, fid: fid == "qwen3-hermes/sglang-malformed-json-in-tags",
        notes="Recovery contract section 4: the fixture does not accept exception.")
drops_finding("ollama")
finding("ollama-other", "ollama", "untriaged_discrepancy",
        "Other Ollama discrepancies (bare <function=...> without <tool_call>, text around Gemma calls, harmony builtin recipient and stray commentary header).",
        lambda c, fid: True)

finding("transformers-gemma4-response-template", "transformers", "engine_bug",
        "Gemma 4 response_template (tokenizer.parse_response) raises 'json: could not parse after dialect transforms' for tool names with '-' or '.', object keys with spaces, and marker text in strings.",
        lambda c, fid: any("dialect transforms" in (r["detail"] or "") for r in c["checks"]),
        direct="repro/transformers_gemma4_hyphenated_name.py")
finding("transformers-gemma4-malformed-call-raises", "transformers", "engine_bug",
        "Gemma 4 response_template raises 'json parser could not parse region as JSON' on a call without an argument object, instead of returning no call or the text as content.",
        lambda c, fid: fid == "gemma4/vllm-malformed-no-brace",
        notes="Recovery contract section 4: the fixture does not accept exception.")
finding("transformers-gemma4-content-overwritten", "transformers", "engine_bug",
        "Gemma 4 response_template: in non-streaming, text after a call replaces the text before it ('Some text before … after' -> 'after'); streaming keeps both.",
        lambda c, fid: fid == "gemma4/sglang-text-around-call",
        notes="content is the template's implicit field and is declared without repeats/join (google/gemma-4-31B-it@842da379 tokenizer_config.json), so ResponseParser._close_current (transformers 5.17.0, src/transformers/utils/chat_parsing/response_parser.py L362-373) assigns each closed content segment over the previous one. Streaming forwards every region_chunk, so it keeps both segments. Neither Gemma 4 test in tests/utils/test_chat_parsing.py at v5.17.0 (L554-610) has text around a call. Per docs/formats/gemma4.md, Gemma 4 stops at <|tool_response>, so text after a call reaches the parser only if the model does not stop there; vllm-gemma4-text-around-call rests on the same SGLang engine test. Not covered by a fixture: a whitespace-only gap between two calls wipes the earlier text the same way.")
drops_finding("transformers")
finding("transformers-other", "transformers", "untriaged_discrepancy",
        "Other transformers discrepancies.",
        lambda c, fid: True)

assigned = collections.defaultdict(list)
for eng, d in runs.items():
    for c in d["cases"]:
        if c["status"] != "fail":
            continue
        fid = c["fixture_id"]
        for f in F:
            if f["engine"] == eng and f["sel"](c, fid):
                assigned[f["id"]].append(fid); break
        else:
            print("UNASSIGNED", eng, fid)

out = []
total = collections.Counter()
for f in F:
    ids = assigned.get(f["id"], [])
    if not ids:
        continue
    total[(f["engine"], f["classification"])] += len(ids)
    rep = ids[0]
    out.append({
        "id": f["id"], "engine": f["engine"], "engine_version": runs[f["engine"]]["engine"]["version"],
        "classification": f["classification"], "summary": f["summary"], "upstream": f["upstream"],
        "fixtures": ids,
        "repro": f"uv run canitoolcall run --engine {f['engine']} --id {rep} --observed all --env HF_HUB_OFFLINE=1",
        "direct_repro": f["direct_repro"],
        **({"notes": f["notes"]} if f["notes"] else {}),
    })
with open(f"{SNAP}/triage.jsonl", "w") as fh:
    for o in out:
        fh.write(json.dumps(o, ensure_ascii=False) + "\n")
for k, v in sorted(total.items()):
    print(k, v)
for o in out:
    print(f'{o["engine"]:12} {o["classification"]:28} {len(o["fixtures"]):3}  {o["id"]}')
