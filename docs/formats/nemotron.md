# NVIDIA Nemotron 3 and 3.5, slug `nemotron`

**Models** (Hugging Face `nvidia/` org, listed 2026-11-19):
- NVIDIA-Nemotron-3-Nano-4B-BF16 (2026-03, the reference whose template renders the `v3-*` fixtures) and Nemotron-3-Nano-30B-A3B (2025-12)
- NVIDIA-Nemotron-3-Super-120B-A12B (2026-03)
- NVIDIA-Nemotron-3.5-Lightning-30B-A3B (2026-08)
- NVIDIA-Nemotron-3-Ultra-550B-A55B (2026-06)

All five are `NemotronHForCausalLM` (`model_type: nemotron_h`) and share one vocabulary. **Not covered:**
NVIDIA-Nemotron-3.5-Bolt (`Gemma4ForConditionalGeneration`, a Gemma 4 style `<|tool_call>call:NAME{…}<tool_call|>`
template; see [`gemma4.md`](gemma4.md)), the image-text NVIDIA-Nemotron-3.5-Super-VL-120B-A12B and
Nemotron-3-Nano-Omni-30B-A3B-Reasoning, the `-Base-BF16` and `-GenRM` repos, the FP8/NVFP4/GGUF quantizations
(templates not checked), and the earlier Nemotron Nano v2 (`<TOOLCALL>` JSON).

**Adapter scope.** The vLLM, SGLang and Ollama rules name only the five BF16 repos above, so every other repo id is
reported `unsupported` (no mapping) rather than assumed to share a template. vLLM and Ollama match the whole repo name
(`(^|/)NVIDIA-Nemotron-…-BF16$`). SGLang's `ParserRule` only supports case-insensitive substrings, so there an id that
adds a prefix or suffix to one of the five `NVIDIA-Nemotron-…-BF16` names would also match. No such repo was found on
2026-11-19 or 2026-12-11; `nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2` has no `NVIDIA-` prefix, so it matches no rule.

**Why a family of its own, not a `qwen3-xml` variant.** Issue [#5](https://github.com/redd34/canitoolcall/issues/5)
asks for a variant of an existing family when the format is the same. The tool-call block is exactly the Qwen3-Coder
XML format of [`qwen3-xml`](qwen3-xml.md), and every engine reuses its Qwen3-Coder tool parser. What differs is
everything around it, and that is what the engines configure per family:
- **Reasoning parsers.** vLLM selects `nemotron_v3` and SGLang `nemotron_3` for these models (model cards, below),
  not the `qwen3` reasoning parser (or none, for Qwen3-Coder) that the `qwen3-xml` rules select. vLLM's `nemotron_v3`
  strips trailing reasoning whitespace and swaps reasoning and content when thinking is off and the content is empty;
  Ollama wraps its Qwen3-Coder parser in `Nemotron3NanoParser`. A variant would mix these parser pairs into the
  `qwen3-xml` cells.
- **Reasoning framing.** The Qwen3.5+ templates close reasoning with `</think>\n\n` and pre-fill
  `<think>\n\n</think>\n\n` when thinking is off. Nemotron 3 closes with `\n</think>\n`, Nemotron 3.5 with `</think>\n`
  before a call and a bare `</think>` before an answer, and both pre-fill an empty `<think></think>` when thinking is
  off.
- **Vocabulary and stop tokens.** A different tokenizer (`<think>` is id 12; 151667 or 248068 in Qwen) and, for
  Nano-4B, an `eos_token_id` that is `</s>` only.

A separate slug keeps those results apart in the matrix. The maintainer decides in the PR whether to keep it or fold it
into `qwen3-xml` as a variant.

## Format

The tool-call block is identical to `qwen3-xml`:
- `<tool_call>` + `\n` + `<function=NAME>` + `\n`
- zero or more `<parameter=KEY>` + `\n` + VALUE + `\n` + `</parameter>` + `\n`
- `</function>` + `\n` + `</tool_call>` + `\n`

Parallel calls are consecutive blocks; each ends with its own `\n`, so the last call is followed by `\n` and then the
stop token `<|im_end|>`.

**Values are raw text, not JSON.** Strings are inserted verbatim (quotes, `<`, newlines). Objects and arrays are
`tojson`. Every other value goes through Jinja `| string`, so **`false`/`true`/`null` render as the Python literals
`False`/`True`/`None`**, like the older Qwen3-Coder template. A parser needs the tool's JSON schema to coerce a value
back (`3` is an integer only if the schema says so; `None` is `null` for an `["integer", "null"]` schema).

Rendered with transformers 5.17.0 `apply_chat_template` from **NVIDIA-Nemotron-3-Nano-4B-BF16** (rev `dfaf35d`),
the conversation from [README.md §3](README.md#3-how-the-examples-were-produced-reproducible) (the system prompt and
the tool list are omitted here):

```
<|im_start|>user
Weather in Zürich and find cafés.<|im_end|>
<|im_start|>assistant
<think>
I should call the tools.
</think>
<tool_call>
<function=get_weather>
<parameter=city>
Zürich
</parameter>
<parameter=unit>
c
</parameter>
</function>
</tool_call>
<tool_call>
<function=search>
<parameter=query>
café "best"
</parameter>
<parameter=filters>
{"tags": ["a", "b"], "max": 3}
</parameter>
</function>
</tool_call>
<|im_end|>
<|im_start|>user
<tool_response>
{"temp": 20}
</tool_response>
<tool_response>
[]
</tool_response>
<|im_end|>
<|im_start|>assistant
<think>
Summarize.
</think>
It is 20 °C.<|im_end|>
```

Nemotron-3-Nano-30B-A3B (same template file) and Nemotron-3-Super-120B-A12B render the same text. Super's template
only adds a `low_effort` kwarg that appends `{reasoning effort: low}` to the last user message.

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B** (rev `a9904d2`) renders the same calls, but reasoning closes without the
newline before `</think>`, and a final answer follows `</think>` directly:

```
<|im_start|>assistant
<think>
I should call the tools.</think>
<tool_call>
<function=get_weather>
…
<|im_start|>assistant
<think>
Summarize.</think>It is 20 °C.<|im_end|>
```

Nemotron-3-Ultra-550B-A55B renders like Lightning. Its template only adds a `medium_effort` kwarg (appends
`{reasoning effort: efficient}`).

**Where the shapes come from.** These are how each template serializes an assistant turn from history, which is what
the fixtures render; they are not observations of generated text. The Nemotron 3 templates build the turn as
`"<think>\n" ~ reasoning_content ~ "\n</think>\n" ~ content`
([Nano-4B #L108](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/chat_template.jinja#L108),
[Super #L109](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/chat_template.jinja#L109)),
the 3.5-generation templates as `"<think>\n" ~ reasoning_content ~ "</think>" ~ content`
([Lightning #L100](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/chat_template.jinja#L100),
[Ultra #L101](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/blob/77df655d5e9f8362164ed14dd8b48f8bce657498/chat_template.jinja#L101)).
A tool-calling turn then writes `(content | trim) ~ '\n'` before the first `<tool_call>`
([Nano-4B #L126](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/chat_template.jinja#L126),
[Lightning #L116](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/chat_template.jinja#L116)),
so both variants have `</think>\n<tool_call>`; an answer turn writes `content | trim`
([Nano-4B #L162](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/chat_template.jinja#L162),
[Lightning #L149](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/chat_template.jinja#L149)),
which keeps 3's `</think>\n` and 3.5's bare `</think>` before the answer. What the models actually generate may
differ (see vllm#62078 below for one reported difference).

| Variant (`family.json`) | Repos | Reasoning before a call | Reasoning before an answer |
|---|---|---|---|
| `nemotron-3` | Nano-4B, Nano-30B-A3B, Super-120B-A12B | `R\n</think>\n<tool_call>` | `R\n</think>\nANSWER` |
| `nemotron-3.5` | Lightning-30B-A3B, Ultra-550B-A55B | `R</think>\n<tool_call>` | `R</think>ANSWER` |

Text content before a call is written as `CONTENT\n<tool_call>…`.

### Reasoning
- **Thinking is on by default** (`enable_thinking` defaults to true). The generation prompt is
  `<|im_start|>assistant\n<think>\n`, so a completion starts **inside** the reasoning, with no opening tag.
- **`enable_thinking=false`:** the generation prompt is `<|im_start|>assistant\n<think></think>`. A call then starts
  with `\n<tool_call>`, and an answer starts directly after `</think>`.
- **History:** `truncate_history_thinking` (default true) drops the reasoning of assistant turns before the last user
  message. The reasoning of tool-calling turns after it is kept.
- The tool instructions in the system prompt say: "You may provide optional reasoning for your function call in
  natural language BEFORE the function call, but NOT after".

## Special tokens (all five repos)

| id | token | special? |
|---|---|---|
| 2 | `</s>` (`generation_config.json` `eos_token_id`) | yes |
| 10 | `<\|im_start\|>` | yes |
| 11 | `<\|im_end\|>` (tokenizer `eos_token`; in `eos_token_id` except for Nano-4B) | yes |
| 12 / 13 | `<think>` / `</think>` | no |
| 14 / 15 | `<tool_call>` / `</tool_call>` | no |
| 16 / 17 | `<tool_response>` / `</tool_response>` | no |

`<function=`, `<parameter=`, `</parameter>` and `</function>` are **not** single tokens (`<function=` is
`[1060, 5165, 1061]`), so they can be split across stream deltas.

**Stop tokens.** Nano-4B's `generation_config.json` lists only `eos_token_id: 2` (`</s>`), while its tokenizer's
`eos_token` is `<|im_end|>`, the token that ends every assistant turn. The other four list `[2, 11]`. The fixtures cut
at either.

## Template sources

| Model | URL | `template_sha256` |
|---|---|---|
| Nemotron-3-Nano-4B-BF16 | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/chat_template.jinja | `ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862` |
| Nemotron-3-Nano-30B-A3B-BF16 | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/chat_template.jinja | same file as Nano-4B |
| Nemotron-3-Super-120B-A12B-BF16 | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/chat_template.jinja | `575fb74f54ed264df9047d0ecce3c98938aae953fb4f50356675706264cbb68a` |
| Nemotron-3.5-Lightning-30B-A3B-BF16 | https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/chat_template.jinja | `58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9` |
| Nemotron-3-Ultra-550B-A55B-BF16 | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/blob/77df655d5e9f8362164ed14dd8b48f8bce657498/chat_template.jinja | `82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc` |

llama.cpp ships the Nano template as
[`models/templates/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja`](https://github.com/ggml-org/llama.cpp/blob/a25c9865fe03c954c93fd755b5d79ae86ba99750/models/templates/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja)
(byte-identical, same sha256).

**Licenses:** Nano and Super are under the
[NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
(`LICENSES/nvidia-nemotron-open-model-license.txt`); Lightning and Ultra under OpenMDW-1.1
(`LICENSES/openmdw-1.1.txt`, copied from Lightning's `LICENSE`).

## Engine parser mapping

| Engine (pin) | Tool parser | Reasoning parser |
|---|---|---|
| vLLM v0.36.0 (`770a0d5`) | `qwen3_coder` → `Qwen3EngineToolParser` ([`vllm/tool_parsers/__init__.py#L210-L213`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/tool_parsers/__init__.py#L210-L213)) | `nemotron_v3` → `NemotronV3ParserReasoningAdapter` ([`vllm/reasoning/__init__.py#L147-L150`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/reasoning/__init__.py#L147-L150)); grammar [`vllm/parser/nemotron_v3.py`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/parser/nemotron_v3.py): `qwen3_config` with `strip_trailing_reasoning_whitespace=True`, and reasoning/content swapped when `enable_thinking=false` and the content is empty. `nemotron_v3.py` has the same code as v0.30.0 (v0.35.0 edits only its docstring markup) and both adapter modules are byte-identical to v0.30.0; the inherited `Qwen3Parser` gained a streaming argument-value extender in v0.34.0. All of these files are byte-identical in v0.36.0 except `qwen3.py`, whose constructor was reordered |
| SGLang (links are to the v0.5.20 source; the pin is now 1.0.1, which has the same parser names and classes and gave the same status for every fixture as 1.0.0 and 0.5.23, see below) | `qwen3_coder` → `Qwen3CoderDetector` ([`function_call_parser.py#L98`](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/function_call/function_call_parser.py#L98)) | `nemotron_3` → `Nemotron3Detector` ([`reasoning_parser.py#L1018-L1043`](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/parser/reasoning_parser.py#L1018-L1043), registered at [#L2190](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/parser/reasoning_parser.py#L2190)): `<think>`/`</think>`, `tool_start_token="<tool_call>"`, default from `enable_thinking` |
| llama.cpp `a25c9865` | specialized handler "Qwen3-Coder", selected from the template ([`common/chat.cpp#L1212-L1220`](https://github.com/ggml-org/llama.cpp/blob/a25c9865fe03c954c93fd755b5d79ae86ba99750/common/chat.cpp#L1212-L1220): "Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, …"). Tests: [`tests/test-chat.cpp#L2686-L2687`](https://github.com/ggml-org/llama.cpp/blob/a25c9865fe03c954c93fd755b5d79ae86ba99750/tests/test-chat.cpp#L2686-L2687) | same handler |
| Ollama v0.40.26 | `nemotron-3-nano` and `nemotron-3.5-nano` both construct `Nemotron3NanoParser` ([`model/parsers/parsers.go#L104-L105`](https://github.com/ollama/ollama/blob/e26e8ad74e547a85e3c723c7410cee2ffe87cedf/model/parsers/parsers.go#L104-L105)), which wraps `Qwen3CoderParser` ([`model/parsers/nemotron3nano.go`](https://github.com/ollama/ollama/blob/e26e8ad74e547a85e3c723c7410cee2ffe87cedf/model/parsers/nemotron3nano.go)). Imports of every `nemotron_h` architecture get `nemotron-3-nano` ([`create/metadata.go#L368-L369`](https://github.com/ollama/ollama/blob/e26e8ad74e547a85e3c723c7410cee2ffe87cedf/create/metadata.go#L368-L369) for safetensors, [`server/create.go#L896-L898`](https://github.com/ollama/ollama/blob/e26e8ad74e547a85e3c723c7410cee2ffe87cedf/server/create.go#L896-L898) for GGUF); the library's `nemotron-3.5-lightning` names `nemotron-3.5-nano` (read 2027-01-01) | built in (`Nemotron3NanoParser`) |
| transformers 5.27.1 | none: no Nemotron 3/3.5 text repo ships a `response_template` (only the Gemma 4 based Bolt does), so the adapter reports `unsupported` | |
| mlx-lm v0.32.2 (`93e6d4a`) | `qwen3_coder` (`mlx_lm/tool_parsers/qwen3_coder.py`), inferred from the template: no repo sets `tool_parser_type` and the `nemotron_h` model module has no `TOKENIZER_DEFAULTS`, so `_infer_tool_parser` decides, and it returns `qwen3_coder` when the chat template contains `<tool_call>\n<function=` ([`mlx_lm/tokenizer_utils.py#L647-L652`](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/tokenizer_utils.py#L647-L652)). Run on 2026-12-21 (mlx-lm 0.32.2, mlx 0.32.4, macOS arm64, `HF_HUB_OFFLINE=1`) on all five pinned revisions: `mlx_lm.utils.load_tokenizer` gave `init_kwargs["tool_parser_type"] == "qwen3_coder"`, a direct `_infer_tool_parser` call gave `qwen3_coder`, `_tokenizer_defaults` gave `None`, and the chat template sha256 matched the table above | no reasoning parser names: `_infer_thinking` picks `<think>`/`</think>` (ids 12/13) from the vocab for all five, and in the replays `ResponseGenerator._tokenize` returned the initial state `reasoning` with thinking on (prompt ending `<think>\n`) and `normal` with `enable_thinking=false` (prompt ending `<think></think>`) |

**Replay status.** The committed [December 17, 2026 snapshot](../../results/2026-12-17/README.md) (Linux x86_64)
has all 33 fixtures in each of its six reports. Four engines were scored. The other two reported all 33 unsupported.

| Engine and pin | Pass | Soft pass | Fail | Unsupported |
|---|---:|---:|---:|---:|
| llama.cpp a25c9865 | 11 | 13 | 9 | 0 |
| Ollama 7af39318 | 9 | 18 | 6 | 0 |
| SGLang 1.0.0 | 3 | 19 | 11 | 0 |
| vLLM 0.34.0 | 19 | 3 | 11 | 0 |
| mlx-lm 0.32.2 | 0 | 0 | 0 | 33 |
| transformers 5.27.1 | 0 | 0 | 0 | 33 |

Three things changed after the snapshot. The mlx-lm adapter now maps this family, and a 2026-12-21 replay scored all 33 (see
the mlx-lm observations below). The vLLM pin moved to 0.35.0 and then 0.36.0, which gave the same counts as 0.34.0 on
2026-12-21 and 2027-01-01. The Ollama pin moved to v0.40.26, which gave the same status for all 33 fixtures as `7af39318` on 2027-01-01.

**Official recommendations (model cards):**
- Nemotron-3-Super-120B-A12B ([README.md#L279-L281](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/README.md#L279-L281)) and Nemotron-3.5-Lightning ([README.md#L295-L296](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/README.md#L295-L296)): vLLM `--reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder`.
- The same cards for SGLang ([Super #L305-L306](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/README.md#L305-L306), [Lightning #L363-L364](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/README.md#L363-L364)): `--reasoning-parser nemotron_3 --tool-call-parser qwen3_coder`.
- The Nano cards ([Nano-4B #L255-L257](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/README.md#L255-L257), [Nano-30B #L324-L326](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/README.md#L324-L326)) recommend `--tool-call-parser qwen3_coder` with a reasoning-parser **plugin** downloaded from the model repo (`nano_v3_reasoning_parser.py`, `--reasoning-parser nano_v3`). That is repository code, not engine code, so this suite does not run it; the adapters use the engine's built-in `nemotron_v3` / `nemotron_3`, which the Super and Lightning cards name for the same format. The Nano-30B card's SGLang line (`--reasoning-parser nano_v3`, [#L401-L402](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/README.md#L401-L402)) names a parser that is not registered in SGLang 0.5.20's `DetectorMap`.

## Known edge cases

Open engine issues that name Nemotron 3 / 3.5 (read 2026-11-19):
- [vllm-project/vllm#62078](https://github.com/vllm-project/vllm/issues/62078) (open since 2026-10-16, reported on
  vLLM 0.31.0 with NVIDIA-Nemotron-3.5-Lightning-30B-A3B and 3.5-Super-VL, `--tool-call-parser qwen3_coder
  --reasoning-parser nemotron_v3`): a string value that ends in a newline loses it. The template writes the value and
  then `\n</parameter>`, so a value's own trailing `\n` and the wrapper `\n` are adjacent, and the report says the
  models **generate** only one of them. The parser strips exactly one leading and one trailing newline
  (`_trim_wrapping_newlines`, present at the pin:
  [`vllm/parser/qwen3.py#L62-L68`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/parser/qwen3.py#L62-L68)),
  which is correct for the template's own rendering. The issue proposes a template change plus a no-trim converter.
  The `*-trailing-newline-string` fixtures are the template-rendered form (two newlines, recoverable); there is no
  `bug_report` fixture, because the issue quotes the parsed arguments, not the raw model output.
- [vllm-project/vllm#49412](https://github.com/vllm-project/vllm/issues/49412) (open since 2026-07-22): streaming and
  non-streaming return different `content` whitespace at tool-call boundaries for the ParserEngine parsers, naming
  `nemotron_v3` (it subclasses the Qwen3 parser). The non-streaming path strips content when tools are called; the
  streaming path does not. This is the same boundary whitespace the `soft_pass` rows below report.
- [vllm-project/vllm#39103](https://github.com/vllm-project/vllm/issues/39103) (open since 2026-04-06, Nemotron-3-Super
  NVFP4): adding `--reasoning-config` with `--reasoning-parser nemotron_v3` returns every response as reasoning
  (`content: null`). The suite does not pass `--reasoning-config`, so the replays do not exercise it.

The tool-call parsers are the Qwen3-Coder ones, so the [`qwen3-xml`](qwen3-xml.md) edge cases apply too. In the
December 17 snapshot, vLLM 0.34.0 and SGLang 1.0.0 fail the same 11 fixtures. Local macOS arm64 replays agreed: SGLang
0.5.23 and 1.0.0 (2026-12-15), SGLang 1.0.1 against 1.0.0 (2026-12-27), vLLM 0.35.0 against 0.34.0 (2026-12-21) and vLLM 0.36.0 against 0.35.0 (2027-01-01) gave the same status for every fixture. The
contributing session (commit `646d869`) reported the same counts on SGLang 0.5.20. They show:

| Fixture | Observation |
|---|---|
| `*-python-literals` | vLLM and SGLang return `"None"` (a string) for an `["integer", "null"]` parameter rendered as `None`; `False` is coerced correctly |
| `*-marker-in-arguments` | both split the value at `<parameter=KEY>` inside it (a phantom `KEY` argument). SGLang's per-token stream also re-enters reasoning at the literal `<think>` in the value |
| every `*-truncated-*` cut inside or after a call (all but `v3-truncated-in-reasoning`, both variants) | both return the unfinished call (the `truncated-call-returned` policy finding of [`recovery.md`](recovery.md) §2) |
| `*-trailing-newline-string` | both return `alpha\n\nomega\n` (one wrapper newline stripped; the rendered form of the vllm#62078 value is recovered) |
| reasoning / content whitespace | SGLang keeps the `\n` before `</think>` and returns the `\n` markup after the calls as content (`soft_pass`); vLLM's `nemotron_v3` strips the trailing reasoning newline |

**mlx-lm 0.32.2** (mlx 0.32.4, macOS arm64, `HF_HUB_OFFLINE=1`, 2026-12-21; `canitoolcall run --engine mlx_lm --family
nemotron`): `pass=6 soft_pass=23 fail=4`, no `error` or `unsupported`. Every strategy (non-streaming and all eight
streaming chunkings) gave the same status for every fixture. Not backed by a committed `results/` snapshot.

| Fixture | Observation (mlx-lm) |
|---|---|
| `*-marker-in-arguments` (`fail`) | No call is returned and no exception is raised. The `<tool_call>` and `</tool_call>` marker tokens inside the value end the tool block: `parse_tool_call` gets the text up to `Wrap each call in <tool_call> and `, raises `ValueError: No function provided.`, and `ToolCallFormatter` logs a warning and drops the call ([`mlx_lm/server.py#L89-L97`](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/server.py#L89-L97)). The rest of the value leaks: `, with <function=NAME> and <parameter=KEY> inside; reasoning goes in ` becomes content, and after the `<think>` token in the value `.\n</parameter>\n</function>\n</tool_call>\n` is appended to the reasoning |
| `*-truncated-before-close-tool-call` (`fail`) | The call cut after `</function>` (no `</tool_call>`) is returned as complete (`get_weather {"city": "Berlin", "unit": "celsius"}`): at the end of generation `handle_completion` parses an unclosed tool block ([`server.py#L1666-L1668`](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/server.py#L1666-L1668)), and the `qwen3_coder` regex only needs `</function>` (the `truncated-call-returned` finding of [`recovery.md`](recovery.md) §2) |
| `*-truncated-in-parameter-value`, `v3-truncated-before-close-function` (`pass`) | The same end-of-generation parse raises `No function provided.` (no `</function>`), so no call is returned and the cut call text is dropped (content is `\n`) |
| `*-truncated-second-parallel-call` (`soft_pass`) | The first, complete call is returned; the cut second one is dropped |
| `*-python-literals`, `*-trailing-newline-string`, `*-schema-coercion` | Arguments match: `None` becomes `null` for the `["integer", "null"]` parameter, `False` becomes `false`, and the trailing-newline value is `alpha\n\nomega\n` |
| reasoning / content whitespace (`soft_pass`, 23 fixtures) | The `\n` markup between and after the calls is returned as content (`\n\n` for one call). `nemotron-3` reasoning keeps its trailing `\n` (the template's `\n</think>`); `nemotron-3.5` reasoning has none. In `v3-no-call` and `v3-content-before-call` the content also keeps the `\n` after `</think>` |

## Fixtures (`fixtures/nemotron/`)

| File | Source | Generator |
|---|---|---|
| `v3-render.jsonl` | template renders of Nemotron-3-Nano-4B (reference); Nano-30B-A3B and Super-120B-A12B are listed in `models` because they render byte-identical ids | `scripts/fixtures/nemotron/build.py` |
| `v35-render.jsonl` | template renders of Nemotron-3.5-Lightning-30B-A3B (reference); Ultra-550B-A55B listed when identical | same |
| `truncated.jsonl` | token prefixes of those renders (what `max_tokens` produces), labelled by [`recovery.md`](recovery.md) §2 | same |

Conventions:
- Default fixtures leave `thinking` unset (the template default, on). `raw_output` then starts inside the reasoning,
  and `generation_prompt` is recorded only when it differs from the default (`enable_thinking=false`).
- Expected `reasoning_content` and `content` omit the markup newlines around `</think>` and between text and
  `<tool_call>`, so engines that keep them get `soft_pass`.
- Scalar arguments are expected in their JSON-schema type (`False` with a boolean schema is `false`, `None` with
  `["integer", "null"]` is `null`).
- `*-marker-in-arguments` values contain `<tool_call>`, `</tool_call>` and `<think>` (as their marker tokens) and the
  text `<function=NAME>` and `<parameter=KEY>`, none at a line start and no `</parameter>`. A value always ends with
  `\n</parameter>`, so only one parse is consistent with the template.
- Tags `x-nemotron3` / `x-nemotron35` name the reference template.
