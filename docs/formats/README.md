# Tool-call format notes

One file for each model family. Each file gives the exact raw text the model emits for tool calls, and for reasoning where the family has it. It also lists the special tokens, the source template (URL and revision), the engine parsers that handle the format, and known edge cases with bug-report URLs.

These notes are the reference for writing fixtures. Some pages count a family's fixtures without `derived-truncated.jsonl`, which holds cut-off versions of other fixtures. Every rendered example in these files came from **running the official template or encoder locally**. Nothing here was typed in by hand. Section 3 lists the tools used.

## 1. Families covered

| Slug | Family | Current models (HF, 2026-09) | Tool-call shape |
|---|---|---|---|
| [`qwen3-hermes`](qwen3-hermes.md) | Qwen3 (2504 and 2507), Qwen2.5 | Qwen3-0.6B…32B, Qwen3-*-2507 | `<tool_call>\n{"name":…, "arguments":…}\n</tool_call>` + `<think>` |
| [`qwen3-xml`](qwen3-xml.md) | Qwen3-Coder, Qwen3.5, Qwen3.6, Qwen3.8 | Qwen3-Coder-30B-A3B, Qwen3-Coder-Next, Qwen3.5-9B, Qwen3.6-35B-A3B, Qwen3.8-27B | `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>…` |
| [`gpt-oss`](gpt-oss.md) | gpt-oss (Harmony) | gpt-oss-20b, gpt-oss-120b, gpt-oss-safeguard | `<\|start\|>assistant<\|channel\|>commentary to=functions.NAME <\|constrain\|>json<\|message\|>{…}<\|call\|>` |
| [`deepseek`](deepseek.md) | DeepSeek V3/R1 → V3.1 → V3.2 → V4 → V4.1 | DeepSeek-V4.1-Flash, V4-Flash(-0731), V4-Pro, V3.2, V3.1, R1-0528 | 5 incompatible formats: full-width `<｜tool▁calls▁begin｜>` tokens (V3/R1, V3.1), then DSML XML (V3.2 `function_calls`, V4 `tool_calls`, V4.1 ` calls`) |
| [`kimi`](kimi.md) | Kimi K2.x and K3 | Kimi-K2-Instruct(-0905), K2-Thinking, K2.5, K2.6, K2.7-Code, K3 | K2: `<\|tool_calls_section_begin\|>…<\|tool_call_begin\|>functions.NAME:IDX<\|tool_call_argument_begin\|>{…}`; K3: "XTML" `<\|open\|>call tool="…"<\|sep\|>…` |
| [`glm`](glm.md) | GLM-4.5, 4.6, 4.7, 5.x | GLM-5.3, GLM-5.3-Flash, GLM-5.2, GLM-4.7(-Flash), GLM-4.5 | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` |
| [`minimax`](minimax.md) | MiniMax M2, M2.1, M2.5, M2.7, M3, M3.1-Flash | MiniMax-M3.1-Flash, M3, M2.7, M2.5, M2.1, M2 | M2.x: `<minimax:tool_call>\n<invoke name="NAME">\n<parameter name="K">V</parameter>…`, the generation prompt opens `<think>`; M3: `]<]minimax[>[<tool_call>` with one element per key (`]<]minimax[>[<city>Zürich]<]minimax[>[</city>`) and `<mm:think>` |
| [`llama`](llama.md) | Llama 3.1, 3.2, 3.3 and 4 | Llama-3.1-8B, 3.2-1B/3B, 3.3-70B, Llama-4-Scout/Maverick | 3.1/3.3: bare JSON `{"name":…, "parameters":…}`; 3.2/4: pythonic `[f(a=1)]` |
| [`mistral`](mistral.md) | Mistral, Magistral, Devstral, Ministral | Mistral-Small-4, Mistral-Medium-3.5, Ministral-3, Devstral-2, Magistral-2509, Mistral-Small-3.2 | depends on tokenizer version: `[TOOL_CALLS][{…}]` (v3/v7), `[TOOL_CALLS]NAME[CALL_ID]ID[ARGS]{…}` (v11), `[TOOL_CALLS]NAME[ARGS]{…}` (v13+) |
| [`gemma4`](gemma4.md) | Gemma 4 (and a note on Gemma 3) | gemma-4-31B-it, 26B-A4B-it, 12B-it, E4B/E2B-it | `<\|tool_call>call:NAME{key:<\|"\|>str<\|"\|>,n:3}<tool_call\|>`: **not JSON** |
| [`nemotron`](nemotron.md) | NVIDIA Nemotron 3 and 3.5 (added 2026-11-19) | Nemotron-3-Nano-4B, 3-Nano-30B-A3B, 3-Super-120B-A12B, 3.5-Lightning-30B-A3B, 3-Ultra-550B-A55B | the `qwen3-xml` call block (`<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>…`) + `<think>` pre-filled; before a call it closes with `\n</think>\n` (3) or `</think>\n` (3.5), before an answer with `\n</think>\n` (3) or a bare `</think>` (3.5) |
| [`seed-oss`](seed-oss.md) | ByteDance Seed-OSS (added 2026-11) | Seed-OSS-36B-Instruct | `<seed:tool_call>\n<function=NAME>\n<parameter=K>V</parameter>…` + `<seed:think>`; non-string values are Python `str()` |
| [`qwen4`](qwen4.md) | Qwen4 (added 2027-01-01) | Qwen4-35B-A3B | the `qwen3-xml` call block with no newline before or between calls + `<think>` pre-filled; a tag counts only as its control token |

Cross-family rules for malformed and truncated output are in [`recovery.md`](recovery.md) (accepted, [#36](https://github.com/redd34/canitoolcall/issues/36)).

### How currency was checked
The HF API was queried by author on 2027-01-01, sorted by creation date. "New" means released after the models in the table above, and not covered unless it says so.
- **Qwen:** Qwen4 (2026-12) is the newest and is covered.
- **DeepSeek:** V4.1-Flash-1017 and V4.1-Flash-1214 are new. V4.1-Flash (2026-09) is covered.
- **Moonshot:** Kimi-K3.1-Pro (2026-11) is new. Its `encoding_k3.py` differs from Kimi-K3's current one only in formatting and comments, and `tiktoken.model` is the same file. Its `tokenizer_config.json` differs only in key order and in leaving out an empty `extra_special_tokens`. We have rendered nothing with it.
- **Z.ai:** GLM-5.4 (2026-12) is new. Its chat template and `tokenizer.json` are the same files as GLM-5.3-Flash's.
- **Google:** Gemma 4 is current.
- **Mistral:** Mistral-Large-4 (2026-09) and the NemoChonk previews (2026-12) are new.
- **OpenAI:** gpt-oss (2025-08) is still the only open-weight LLM.
- **NVIDIA:** Nemotron-3-Nano-4B is the reference the generator renders the Nemotron 3 fixtures from; Nemotron-3.5-Lightning (2026-08) is the 3.5 text model covered. Nemotron-3.5-Bolt (2026-10, Gemma 4 based), Nemotron-3.5-Super-VL (2026-10) and Nemotron-Labs-Dory2.0 (2026-12) are not covered.
- **MiniMax:** M3 (2026-06) and M3.1-Flash (2026-10) are covered, in the template's default thinking mode only.
- **Meta:** there has been no new open-weight Llama since Llama 4 (2025-04). Muse-Spark-Open-816B-A42B (2026-09, custom license, gated) and Muse Glimmer 1.5 (2026-12) are new. Muse Glimmer 1.5 is a new format; we have not looked at the format of Muse Spark Open. Llama is kept because 3.x is still widely used.

### Not covered yet
Ranked by how much they are used and how many of our engines parse them, as judged on 2027-01-01. Being listed is not a promise: see the [roadmap](../ROADMAP.md) and the [backlog](../../WISHLIST.md).

| Model | License | Format | Parser names |
|---|---|---|---|

| Muse-Glimmer-1.5-30B | Apache-2.0 | one message per call, with `<atem:invoke name="…">` inside | vLLM `muse` and `muse_glimmer`, SGLang `muse`, Ollama `glimmer` |
| Inkling-2-Mini, Inkling-2-Small | Apache-2.0 | `<\|message_model\|>NAME<\|content_invoke_tool_json\|>{…}<\|end_message\|>`. Inkling 1 uses another template | vLLM `inkling`, SGLang and Ollama `inkling2` |
| MiniCPM5-2B, MiniCPM5-15B-A2.5B | Apache-2.0 | `<function name="N"><param name="K">V</param></function>`. The 2B model writes Python literals (`True`, `None`) | `minicpm5` in vLLM and SGLang, none in Ollama |
| NemoChonk previews | custom, commercial limits | the `[TOOL_CALLS]NAME[ARGS]{…}` form we already cover, with another vocabulary | vLLM `mistral`, Ollama `nemochonk` |
| LFM2.5, LFM3 | custom (`lfm1.0`), commercial limits | LFM2.5: `<\|tool_call_start\|>[f(a=1)]<\|tool_call_end\|>`; LFM3: like `qwen3-xml` | `lfm2` in vLLM, SGLang and Ollama; Ollama also `lfm3` |
| Ling-3.3-flash | MIT | the `glm` shape with added newlines | `ling3` in vLLM and SGLang |

MiniMax-H3 was listed here before by mistake. It is a video model.

### Templates that changed after our pin
Found with [`scripts/check_template_drift.py`](../../scripts/check_template_drift.py) on 2027-01-01. 25 other files are unchanged on `main`. The script does not check the pinned `openai/harmony` source on GitHub.

| File | Pin | Changed by |
|---|---|---|
| Qwen3.8-27B `chat_template.jinja` | `1d4bf0f2` | `37561816` (2026-11-07): response template and generation tags |
| GLM-5.3 `chat_template.jinja` | `aca966e4` | `ba32f8c1` (2026-10-14): tool-result validation and ordering |
| DeepSeek-V4.1-Flash `encoding/encoding.py` | `dba1be0a` | `314113f8` (2026-10-16): tool images and current-turn thinking |
| Kimi-K3 `encoding_k3.py` | `f831ab66` | `c7945ea0` and `0352df43` (2026-11-24, 2026-12-01): merges consecutive text parts |

We ran the four generators at the new revisions. The 63 fixtures rendered from these files came out the same, text and token ids, so the pins stay.

## 2. Engine versions the parser mappings refer to

| Engine | Version | Commit | Where parsers live |
|---|---|---|---|
| vLLM | v0.36.0 (2026-12-25) | `770a0d5eab903ce8c34f7fd24334cb190dabae94` | Names in `vllm/tool_parsers/__init__.py` and `vllm/reasoning/__init__.py`. Most grammars are now in `vllm/parser/<family>.py`, which is the new "parser engine". The `*_tool_parser.py` classes are thin adapters over it. |
| SGLang | v1.0.1 (2026-12-19) | `48602b700b00aab999a28a1925c8012bec4c604a` | `python/sglang/srt/function_call/function_call_parser.py` (`ToolCallParserEnum`), `python/sglang/srt/parser/reasoning_parser.py` (`DetectorMap`). With `deepseekv4`/`deepseekv41` the server parses output token ids through sgl-deepseek-recipe instead (`python/sglang/srt/entrypoints/openai/serving_deepseek_recipe.py`). v1.0.0 removed the tool-call parser names `qwen25` and `glm45` (`python/sglang/srt/arg_groups/choices.py`, `REMOVED_CHOICES`); `qwen` and `glm` name the same detectors |
| llama.cpp | v0.5.0 (2026-09-23) | tag `v0.5.0` | `common/chat.cpp`, `common/chat-auto-parser*.cpp`, `common/chat-peg-parser.cpp`. There are no per-model format enums any more: formats are `PEG_SIMPLE`/`PEG_NATIVE`/`PEG_GEMMA4`/`PEG_MINIMAX_M3`, derived from the chat template. Test templates are in `models/templates/`. |
| Ollama | v0.40.26 (2026-12-24) | `e26e8ad74e547a85e3c723c7410cee2ffe87cedf` | `model/parsers/parsers.go` (names such as `qwen3`, `qwen3.5`, `qwen3-coder`, `harmony`, `deepseek3`, `deepseek-v41`, `glm-4.7`, `glm-5.3`, `gemma4`, `ministral`). Other families go through the generic template-driven `tools/` package. |

vLLM and SGLang **names differ** for the same format. For example, DeepSeek V3.1 is `deepseek_v31` in vLLM and `deepseekv31` in SGLang, and gpt-oss is `openai` in vLLM and `gpt-oss` in SGLang. Each family file gives both.

## 3. How the examples were produced (reproducible)

The same conversation was rendered for every family:
- a system message and a user message
- an assistant message with `reasoning_content` and **two parallel tool calls**:
  - `get_weather({"city": "Zürich", "unit": "c"})`
  - `search({"query": "café \"best\"", "filters": {"tags": ["a","b"], "max": 3}})`
- two tool results
- a final assistant answer

This covers unicode, embedded quotes, nested objects, arrays, integers and parallel calls in a single render.

**Rendering tools** (in a throwaway venv, not part of the package):
- `transformers==5.17.0` `render_jinja_template` for all HF Jinja templates
- `openai-harmony==0.0.8` for gpt-oss
- `mistral-common==1.12.0` for tekken-tokenizer Mistral models
- DeepSeek's own `encoding/*.py` files for V3.2, V4 and V4.1
- Moonshot's `encoding_k3.py` for Kimi K3
- Qwen's `encoding_qwen4.py` for Qwen4

Each HF file was downloaded at the pinned revision (`/resolve/<sha>/…`).

**Important caveat for fixture authors.** A chat template shows how a *past* assistant turn is serialized back into the prompt. That is usually, but not always, byte-identical to what the model *generates*. Each family file calls out known differences. Examples:
- gpt-oss: the HF template writes `commentary json`, but the harmony library writes `commentary <|constrain|>json`.
- Qwen3.5+: the generation prompt pre-fills `<think>\n`, so the raw completion starts *inside* the reasoning with no opening tag.
- Gemma 4: generation stops on `<|tool_response>`.
