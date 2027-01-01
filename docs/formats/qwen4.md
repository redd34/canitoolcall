# Qwen4, slug `qwen4`

**Models (Qwen):**
- **Qwen4-35B-A3B**, the reference model: rev `c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0 (model card and the repo's `LICENSE`). Architecture `Qwen4MoeForConditionalGeneration`.
- **Qwen4-35B-A3B-FP8**, rev `96ea0a8503cae69ab63ba4710bce595e50d2998e`: the same `encoding_qwen4.py`, `tokenization_qwen4.py`, `tokenizer_config.json` and `generation_config.json`, byte for byte. Its `tiktoken.model` has other line endings and the same tokens and ranks. Fixtures list it, and replays use the reference model.

These were the only two Qwen4 repos under `Qwen` on 2027-01-01.

## Format

The call block is the one of [`qwen3-xml`](qwen3-xml.md):

```
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
…
</function>
</tool_call>
```

Four things differ from Qwen3.5 to 3.8:

1. **No newlines around the parts.** Reasoning, content and calls follow each other directly: `REASONING</think>CONTENT<tool_call>…</tool_call><tool_call>…</tool_call>`. Any newline there is part of the text.
2. **The official renderer is Python, not Jinja.** [`encoding_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py) writes the prompt as token ids. The repo root has no chat template. `tokenizer-compat/` has a Jinja template, a `tokenizer.json` and a transformers `response_template`; Qwen's [tokenizer README](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md) says they are for backward compatibility.
3. **A tag counts only as its control token.** The encoder writes the same characters inside reasoning, content or a call body as ordinary tokens, and the vendor's parser looks only at ids. So a quoted `<tool_call>` or `</think>` is text, and only `output_token_ids` show the difference. `<function=`, `</function>`, `<parameter=` and `</parameter>` are always ordinary text.
4. **No bare `<function=`.** Without `<tool_call>` it is content. Several Qwen3 parsers accept it as a call.

**Values.** A string is written raw, with nothing escaped. Any other value is `json.dumps(value, ensure_ascii=False)`. One newline on each side of the value is markup, and everything between them is the value, including spaces, blank lines and CRLF. A parser needs the tool schema to tell the string `79110` from the number.

### Rendered example

The standard conversation from [`README.md`](README.md#3-how-the-examples-were-produced-reproducible), rendered with the repo's tokenizer at rev `c93e56b`. The system and user turns are left out:

```
<|im_start|>assistant
<think>I should call the tools.</think><tool_call>
<function=get_weather>
<parameter=city>
Zürich
</parameter>
<parameter=unit>
c
</parameter>
</function>
</tool_call><tool_call>
<function=search>
<parameter=query>
café "best"
</parameter>
<parameter=filters>
{"tags": ["a", "b"], "max": 3}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
sunny
<|im_end|>
<|im_start|>tool
[...]
<|im_end|>
<|im_start|>assistant
<think>Summarize.</think>It is sunny.<|im_end|>
```

The system turn starts with `Reasoning effort is set to high.`, then lists the tools and shows the call format above. The user's system message follows as a second system turn.

### Reasoning and the generation prompt

- **Thinking on (default):** the prompt ends with `<|im_start|>assistant\n<think>`, so the output starts inside the reasoning and has no opening tag.
- **Thinking off** (`enable_thinking=False`, or `reasoning_effort="off"`): the prompt ends with `<|im_start|>assistant\n<think></think>`, so the whole output is the answer.
- The encoder strips whitespace around the reasoning and the content of a past turn.

## Special tokens

| Token | Id | Role |
|---|---|---|
| `<\|endoftext\|>` | 248044 | stop token |
| `<\|im_start\|>`, `<\|im_end\|>` | 248045, 248046 | turn start and end; `<\|im_end\|>` is a stop token |
| `<tool_call>`, `</tool_call>` | 248058, 248059 | one call |
| `<think>`, `</think>` | 248068, 248069 | reasoning |

Stop tokens are from `generation_config.json`. The tokenizer is tiktoken-based and needs `trust_remote_code=True`. This project runs it only at the reviewed revision (`REMOTE_CODE_ALLOWLIST` in `adapters/base.py`).

## Sources

| File (rev `c93e56b`) | sha256 |
|---|---|
| `encoding_qwen4.py` (renderer, and the reference parser `parse_assistant_response_ids`) | `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7` |
| `tokenization_qwen4.py` | `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18` |
| `qwen4_detector.py` (the vendor's schema-aware parser for SGLang) | `c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05` |

### Where the vendor's parsers and the fixtures differ

Every rendered fixture is parsed back with the vendor's code. These differences are known:

- **Types.** `parse_assistant_response_ids` takes no tool schema and turns any JSON-looking value into JSON. For the three fixtures with such strings, the calls are checked with `qwen4_detector.py`, which reads the schema.
- **Malformed calls.** It drops or merges a value whose `</parameter>` is missing. The fixtures follow the [recovery contract](recovery.md).
- **Text after a call.** It drops it. The fixture keeps it, as the [spec](../../spec/README.md#expected-results) says, and is tagged `x-policy`.
- **CRLF in a value.** It keeps it. `qwen4_detector.py` turns it into LF. The fixture keeps it, because the encoder writes the value unchanged.

**No fixture:** a string value with `</parameter>` alone on a line. The text has two readings, and the vendor's own parser cuts the value there.

## Engine parser mapping

| Engine (pin) | Tool parser | Reasoning parser |
|---|---|---|
| vLLM v0.36.0 (`770a0d5`) | `qwen4` ([`tool_parsers/__init__.py` L225-L228](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/tool_parsers/__init__.py#L225-L228)), grammar in [`parser/qwen4.py`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/parser/qwen4.py). vLLM selects `tokenizer_mode=qwen4` from the architecture ([`config/model.py` L835-L836](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/model.py#L835-L836)) | `qwen4` ([`reasoning/__init__.py` L176-L179](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/reasoning/__init__.py#L176-L179)) |
| vLLM Rust v0.36.0 | `qwen4` | `qwen4` |
| SGLang v1.0.1 (`48602b7`) | `qwen4` → `Qwen4Detector` ([`function_call_parser.py` L117](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/function_call/function_call_parser.py#L117)) | `qwen4` → `Qwen4ReasoningDetector` ([`reasoning_parser.py` L2794](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/parser/reasoning_parser.py#L2794)) |
| Ollama v0.40.26 | `qwen4`, the Qwen3.5 parser with one option ([`parsers.go` L73-L75](https://github.com/ollama/ollama/blob/e26e8ad74e547a85e3c723c7410cee2ffe87cedf/model/parsers/parsers.go#L73-L75)). The library model `qwen4:latest` is a GGUF whose config names renderer and parser `qwen4` | same |
| HF transformers 5.27.1 | the `response_template` in `tokenizer-compat/tokenizer_config.json`. Loading the repo without `subfolder="tokenizer-compat"` gives a tokenizer without one | same |
| llama.cpp `a25c9865` | **cannot load the model.** The converter does not support `Qwen4MoeForConditionalGeneration`, and [`llama-vocab.cpp`](https://github.com/ggml-org/llama.cpp/blob/a25c9865fe03c954c93fd755b5d79ae86ba99750/src/llama-vocab.cpp) has no pre-tokenizer `qwen4`, the one Ollama's published GGUF names. Newer builds were not checked | same |
| mlx-lm 0.32.2 | **cannot load the model:** there is no `qwen4_moe` in `mlx_lm/models` | same |

**The Ollama vocab file.** `gguf_vocab.sh` exports the vendor's `tokenizer-compat/tokenizer.json` as a Qwen3.5 MoE model, because the pinned converter rejects Qwen4. The sidecar records this. All 248,320 tokens, their types and the merges equal those in the header of Ollama's `qwen4:latest` GGUF (checked 2027-01-01). The pre-tokenizer name does not, so use the file only to turn ids into text. That is all a fixture with `output_token_ids` needs.

## Results at the pins

From the [January 1, 2027 snapshot](../../results/2027-01-01/README.md) (macOS arm64). vLLM Rust is not in it: its row is a local replay on Linux arm64 the same day. 39 fixtures each. llama.cpp and mlx-lm report all 39 `unsupported`.

| Engine | Pass | Soft pass | Fail |
|---|---|---|---|
| vLLM 0.36.0 | 25 | 0 | 14 |
| vLLM Rust 0.36.0 | 35 | 0 | 4 |
| SGLang 1.0.1 | 35 | 0 | 4 |
| Ollama v0.40.26 | 27 | 0 | 12 |
| transformers 5.27.1 | 32 | 1 | 6 |

**vLLM**
- *Quoted control tags* (`marker-tool-call-tags-in-value`, `quoted-call-in-content`, `think-close-in-reasoning`, `tool-call-tag-in-reasoning`): only non-streaming fails. Streams use the token ids. `DelegatingParser.parse` receives the ids but reads only the text ([`abstract_parser.py` L844-L858](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/parser/abstract_parser.py#L844-L858)). In `quoted-call-in-content` it returns a call the model never made.
- *Quoted parameter and function tags* (`marker-close-parameter-in-value`, `marker-open-parameter-in-value`, `marker-close-function-in-value`, `marker-call-end-in-value`): a tag in the middle of a line counts as markup, so the value is cut, or split into an extra argument. In the last two, non-streaming returns `{}` and streams return unterminated JSON ([vllm#74802](https://github.com/vllm-project/vllm/issues/74802)).
- `sglang-crlf-line-endings`: only a `\n` right next to a value is removed. The whole CRLF before the value and the `\r` after it stay in it.
- `sglang-missing-close-parameter-before-function`: `{}` without streaming, invalid JSON in streams.
- `sglang-prose-between-and-after-calls`: non-streaming drops the text after the first call.
- `truncated-in-parameter-value`, `truncated-before-close-tool-call`, `truncated-second-parallel-call`: an unfinished call is returned.

**vLLM Rust**
- `marker-close-parameter-in-value`, `sglang-missing-close-parameter-before-function`: the whole call comes back as content.
- `sglang-missing-close-parameter-before-parameter`: two values are merged into one.
- `sglang-crlf-line-endings`: as in vLLM.

**SGLang**
- `marker-call-end-in-value`: `</function>` and `</tool_call>` inside a value end the call, and the rest leaks into the content ([sglang#57231](https://github.com/sgl-project/sglang/issues/57231)).
- `quoted-call-in-content`: a quoted call becomes a real one ([sglang#57895](https://github.com/sgl-project/sglang/issues/57895)).
- `think-close-in-reasoning`: a quoted `</think>` ends the reasoning ([sglang#56330](https://github.com/sgl-project/sglang/issues/56330)).
- `crlf-in-string`: CRLF in a value becomes LF, as in the vendor's detector.

**Ollama**
- *Quoted markup* (`marker-tool-call-tags-in-value`, `marker-close-parameter-in-value`, `marker-open-parameter-in-value`, `marker-call-end-in-value`) and both `sglang-missing-close-parameter-*` fixtures: the call is read as XML, and an XML error fails the whole response.
- `quoted-call-in-content`, `think-close-in-reasoning`: tags are matched in the text, as in SGLang.
- `tool-call-tag-in-reasoning`: the reasoning after the quoted tag is lost, both without streaming and one token at a time, which is how Ollama streams. Only the synthetic `one` stream, with the whole output in one delta, passes. SGLang passes this fixture.
- `null-string-value`: the string `null` becomes JSON null, whatever the schema says.
- `crlf-in-string`: CRLF becomes LF.
- `sglang-prose-between-and-after-calls`: the spaces around a call are lost.

**transformers**
- The three truncated calls that vLLM returns are returned here too.
- Both `sglang-missing-close-parameter-*` fixtures: the value is dropped, or two values are merged.
- `sglang-prose-between-and-after-calls`: non-streaming keeps only the last piece of text.
- All quoted-markup fixtures pass, because it reads token ids, as `transformers serve` does. We did not test parsing from text, as in the README's `tokenizer.parse_response(generated_text, ...)`. The soft pass, `truncated-after-tool-call-open`, is a newline that differs between the modes.

## Fixtures in this repo

[`scripts/fixtures/qwen4/build.py`](../../scripts/fixtures/qwen4/build.py) (`uv run --script`) generates all 39, deterministically:

- `rendered.jsonl`: 29 `template_render` fixtures from the vendor's encoder.
- `truncated.jsonl`: 5 token-prefix cuts of those renders.
- `imported.jsonl`: 5 `engine_test` fixtures, 4 from SGLang's tests (Apache-2.0) and 1 from Ollama's (MIT), via `imported.py`.

Tags: `x-quoted-markup` marks tags quoted in reasoning or content, `x-schema-coercion` strings that look like JSON, `x-crlf` CRLF line endings, `x-whitespace-in-string` values whose outer whitespace is data.

**Not covered yet:** recorded generations. Every rendered fixture is the encoder's form of a past turn. This project has not checked whether the model itself writes quoted tags as ordinary tokens, as the encoder does. Two reports from live servers say it does: [sglang#57895](https://github.com/sgl-project/sglang/issues/57895) for `</tool_call>` and [sglang#56330](https://github.com/sgl-project/sglang/issues/56330) for `</think>`.
