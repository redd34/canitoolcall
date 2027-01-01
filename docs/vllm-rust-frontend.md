# What changes when `vllm serve` uses the Rust frontend

vLLM has two frontends. Each has its own chat handling, tool-call parsers and reasoning parsers, so the same model output can parse differently. This page says which frontend you get and what we saw change for the models that move.

Checked on 2027-01-01 against vLLM 0.36.0 ([`770a0d5`](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94)) and the main branch that day ([`04eaaa3`](https://github.com/vllm-project/vllm/tree/04eaaa35cab637a65c5d659ab188c4c0a61fe6c7)).

## Which frontend you get

| vLLM | `VLLM_USE_RUST_FRONTEND` when unset | Plain `vllm serve` runs |
|---|---|---|
| 0.36.0, the latest release | [`0`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/envs.py#L598) | the Python frontend, for every model |
| main on 2027-01-01 | [`auto`](https://github.com/vllm-project/vllm/blob/04eaaa35cab637a65c5d659ab188c4c0a61fe6c7/vllm/envs.py#L601) | the Rust frontend when it can serve the setup, otherwise the Python one |

The default changed on main on 2026-12-15 ([vllm#72769](https://github.com/vllm-project/vllm/pull/72769)). No release had it on 2027-01-01, but nightly builds since then do.

**To stay on Python**, set the variable to `0`:

```sh
VLLM_USE_RUST_FRONTEND=0 vllm serve <model> ...
```

**To see which one you run**, look for this line in the startup log. After a fallback to Python it also gives the reason.

```text
Frontend selection: frontend=rust mode=auto
```

On 0.36.0 you can try the new behavior early with `VLLM_USE_RUST_FRONTEND=auto`, or force Rust with `1`.

## Which models `auto` sends to Rust

[`frontend_selection.py`](https://github.com/vllm-project/vllm/blob/04eaaa35cab637a65c5d659ab188c4c0a61fe6c7/vllm/entrypoints/launchers/frontend_selection.py) keeps these on Python:

- models that accept images, audio or video, unless media input is off (`--language-model-only`)
- Mistral checkpoints that vLLM loads with `mistral_common`
- servers with `--api-server-count` above 1, `--grpc`, SageMaker variables or most third-party plugins
- hardware plugins that change how requests are checked or how output length is limited (main only, not 0.36.0)
- speech-to-text models, and models that are not text generators
- anything that `vllm-rs frontend --dry-run` refuses, such as an unknown parser name

A few models need the Rust frontend for media input, such as GLM-5.3-Flash. While media input is on, `auto` never falls back to Python for them: it uses Rust, or stops with an error if you also ask for something only Python has, such as `--grpc`.

For the models in our fixtures when we checked, with the parsers we replay and no other options. We have not checked the models added since: Qwen4, MiniMax M3, GLM-5.3-Flash, GLM-5.4 and the two later DeepSeek-V4.1-Flash updates.

| `auto` picks | Models |
|---|---|
| Rust | DeepSeek V3-0324, V3.1, V3.1-Terminus, V3.2, V4-Flash, V4-Pro; GLM-4.5, 4.5-Air, 4.6, 4.7, 4.7-Flash, 5.3; gpt-oss 20b and 120b; Llama 3.1, 3.2 and 3.3 (text models); MiniMax M2, M2.1, M2.5, M2.7; Nemotron 3 and 3.5; Qwen3 and Qwen3-2507; Qwen3-Coder and Qwen3-Coder-Next; Seed-OSS |
| Python, accepts media | DeepSeek V4.1-Flash, Gemma 4, Kimi K2.6, Llama 4, Qwen3.5, Qwen3.6, Qwen3.8, most newer Mistral models |
| Python, `mistral_common` | Mistral-7B-v0.3, Devstral-Small-2507, Magistral-Small-2506 |
| Python, dry run refuses | Kimi K2-Instruct and K2-Instruct-0905 |
| Depends on `--trust-remote-code` | Kimi K3 |

Kimi K2 is text-only, but the Rust frontend takes any model with `kimi` and `k2` in its name for the [Kimi K2.5 vision model](https://github.com/smg-project/smg/blob/f23bf087be275375580718c57067d5ad5e66fc49/crates/multimodal/src/registry/kimi_k25.rs). We did not test a copy under another name.

Kimi K3 is an image model, but its tokenizer is code from the model repo:

- **Without `--trust-remote-code`**, 0.36.0 cannot load that tokenizer, [treats the model as text-only](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/model.py#L1033-L1048), and the dry run accepts it. So `auto` picks Rust. From the source, the engine then [loads the same tokenizer](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L95-L97), so we expect the start to fail. We did not start a server.
- **With the flag**, we expect Python, because vLLM lists K3 as an image model. We did not run that, because it runs the repo's code.

How we know: we ran the selection code of 0.36.0, and its dry run, on each model's config and tokenizer files. For Llama 3.x we used the `unsloth` copies, because Meta's repos are gated. Apart from Kimi K3, there are three gaps:

- **Nemotron, Qwen3, Qwen3-Coder and Seed-OSS:** the selection code chose Rust, but we did not complete the dry run. We expect it to pass: neither their names nor their configs match a media model in the Rust frontend's list, they have no media files, and the same server starts with the same parsers in our replays.
- **Kimi K2.6:** the selection code stopped with an error, because we did not let it run code from the model repo. It is listed from vLLM's [supported models page](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/docs/models/supported_models.md).
- **Main:** we ran neither part. We read the selection code, which differs only by the hardware plugin rule above. The dry run is Rust code that has also changed since 0.36.0, so its answers may differ.

## What we saw change

This compares our replays of the two frontends at 0.36.0 (the 588 fixtures we had before 2027-01-01, replayed that day), for the models in the Rust row only, so Kimi K3 is not in these counts. Of 358 fixtures with a verdict on both, 54 are fixed on Rust, 34 improve, 23 get weaker and 21 regress. The [compare guide](comparing-versions.md#read-the-answer) defines these words. A fixture is a test case, not a share of real traffic.

### Worse on Rust: Llama 3.x tool calls

This is the one family where ordinary, well-formed calls are lost. **If you serve Llama 3.x with tools, opt out for now.** A lost call reaches the client as plain `content`, with no `tool_calls`.

| Model output | Fixtures | Is it real? |
|---|---|---|
| `{"type": "function", "name": ..., "parameters": ...}` | [`l3-bug-type-function-key-first`](../fixtures/llama/imported.jsonl), [`l3-meta-python-tag-type-function`](../fixtures/llama/recorded.jsonl) | Yes, on a live server. We replayed the second fixture on both frontends, and the first, taken from the issue, only on Python. [vllm#77210](https://github.com/vllm-project/vllm/issues/77210) reports 132 of 135 calls from Llama 3.3 70B lost on Rust and none on Python, on a nightly build (`0.36.0rc1.dev564`). Fix [#77249](https://github.com/vllm-project/vllm/pull/77249) was open on 2027-01-01. |
| `"arguments"` instead of `"parameters"` | [`l3-vllm-arguments-key`, `l3-bug-whole-call-single-delta`, `l3-sglang-python-tag-call`](../fixtures/llama/imported.jsonl) | Yes, and deliberate: a vLLM test, `llama_json_rejects_arguments_key`, requires it. Llama's template asks for `parameters`. We don't know how often the model writes `arguments`. |
| Text, then `<\|python_tag\|>` and the call | [`l3-sglang-text-before-python-tag`](../fixtures/llama/imported.jsonl) | Yes, and deliberate: the Rust parser [looks for a call only if the reply starts with `{`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/rust/src/parser/src/tool/json/llama.rs#L70-L85). A vLLM test, `llama_json_passthrough_never_reenters_tool_parsing`, requires it. Not seen on a live server. |
| Text such as `<\|python_tag\|>` inside an argument | [`l3-marker-in-arguments`](../fixtures/llama/l3-render.jsonl) | Only if the model writes it as a special token, as the replay does. Rust then drops the marker from the argument. Not seen on a live server. |

The `l3-sglang-text-before-python-tag` fixture also uses `arguments`, but `parameters` would not save it. We replayed that variant on Python, which returns the call. For Rust we only read the source.

Text or a line break before a call *without* `<|python_tag|>` is not a difference: Python lost that call too when we replayed it.

A call in the template's own form parses correctly on both when it is the whole reply, with `name` first and then `parameters`, apart from the marker case above. Python also accepts `parameters` before `name`. From the source, Rust does not.

### Worse on Rust: malformed Qwen3-Coder calls

Four fixtures with malformed markup are recovered on Python and not on Rust. In three of them the model leaves out the opening `<tool_call>`, and Rust returns that call as `content`. One of these is a [recorded generation](https://github.com/ollama/ollama/issues/18530). In the fourth a `</parameter>` is missing, and Rust joins two arguments into one.

This is not a reason to trust Python with markup inside an argument. `qwen3-xml/coder-marker-in-arguments` fails on both: Rust returns the whole call as `content` ([vllm#73537](https://github.com/vllm-project/vllm/issues/73537)), and Python returns a damaged call.

### Worse on Rust: non-streaming calls cut off by `max_tokens`

Eleven fixtures, for DeepSeek V3 and V3.1, Llama 3.3 and Qwen3. Rust returns the unfinished call, mostly with broken JSON arguments, where Python returns no call. When streaming, both frontends already return it. Check `finish_reason` and parse the arguments before you run a tool.

### Whitespace only

Rust is cleaner in 29 fixtures. It drops line breaks that Python leaves around reasoning (GLM-4.5, Qwen3) or around the text of a reply (DeepSeek V3.2 and V4, MiniMax, Nemotron, Qwen3, Qwen3-Coder, Seed-OSS). The other five that improve are broken or cut-off outputs where streaming now returns the same text as non-streaming.

Rust is worse in the 23 that get weaker. On Nemotron 3 and 3.5, Rust returns a newline as `content` next to most tool calls, where Python returns none. Some Qwen3 parallel calls and two GLM cases also get extra whitespace.

### Better on Rust

- **DeepSeek V3 and V3.1, streaming:** ordinary calls that Python loses or cuts short, mostly when one update carries several tokens. This is the largest group: 24 fixtures, two of them cut off by `max_tokens`.
- **Llama 3.x, streaming:** a JSON answer that is not a call. Python drops the JSON.
- **MiniMax M2.x:** marker text inside an argument no longer damages the call.
- **Qwen3-Coder:** text after a call is kept in non-streaming replies.
- **gpt-oss:** a reply cut off inside a message header no longer shows the raw header as `content`.
- **Nemotron:** a Python `None` in an argument becomes `null`, not the string `"None"`.
- **GLM, MiniMax, Nemotron and Seed-OSS:** a call cut off by `max_tokens` is not returned. Python returns it, often with arguments missing.

### Kimi K3, if you run it on Rust

Of 25 fixtures, two regress and one is fixed. The two are calls cut off by `max_tokens`, which Rust returns in non-streaming replies and Python does not. The fixed one has marker text inside an argument: Python empties the argument and Rust keeps it.

## Check your own model

Start the same model twice, with `VLLM_USE_RUST_FRONTEND=0` and `=1`, and run the [live probe](probe.md) against each. To repeat our comparison you need Linux for the Rust replay:

```sh
bash scripts/engines/vllm.sh
bash scripts/engines/vllm_rust.sh
uv run canitoolcall run --engine vllm --family llama --out results/frontends
uv run canitoolcall run --engine vllm_rust --family llama --out results/frontends
uv run canitoolcall compare results/frontends/vllm-0.36.0.json results/frontends/vllm_rust-0.36.0.json \
  --model meta-llama/Llama-3.3-70B-Instruct
```

## What we did not test

- **The Rust code on main.** All results are from the 0.36.0 release, and the parsers on main have changed since.
- **A live server or real generations.** We replay recorded token ids through the real server code. The live counts above are the reporter's.
- **Prompts.** The two frontends render chat templates with different code. We did not compare the rendered prompts.
- **Constrained output.** Tests used `tool_choice: "auto"` without `strict` tools.
- **Media models on Rust.** With `--language-model-only`, `auto` can send the models in the second row to Rust. Their differences are not listed here.
- **Other models, parsers and endpoints**, such as `/v1/responses` and `/v1/messages`.
