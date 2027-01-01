# CanIToolCall design

How the tool works inside, and the contract every engine adapter follows. The fixture, results and matrix formats are in [`spec/README.md`](../spec/README.md), and each family's raw format is in [`docs/formats/`](formats/README.md). To add a family or an adapter, start with [CONTRIBUTING.md](../CONTRIBUTING.md).

## What the tool does

CanIToolCall replays raw model outputs (**fixtures**) through each inference engine's **own parser code**, offline, with no GPU and no model weights. It parses each fixture once without streaming and once per chunking strategy, then checks the results against the expected parse and against each other. Results are JSON files, rendered into a static family × engine matrix.

An adapter counts only if it runs the engine's genuine parser code at a pinned version. If something cannot run, it is reported as `unsupported`, never guessed.

## Architecture

```
fixtures/<family>/*.jsonl ──► fixtures.py (load + validate)
                                   │
canitoolcall run --engine E ──► runner.py ── WorkerClient ──(JSON lines over stdin/stdout)──┐
   (main dev env, .venv)           │                                                        │
                                   │                   .venvs/E/bin/python -m canitoolcall.adapters.worker E
                                   │                          │   (PYTHONPATH=<repo>/src, stdlib-only core)
                                   │                          ▼
                                   │                   adapters/E.py (Adapter) ──► engine parser code
                                   │                          │     (vLLM/SGLang/transformers/mlx-lm: in-process Python;
                                   │                          │      llama.cpp/Ollama: compiled harness subprocess)
                                   ▼                          │
                          checks.py ◄── Observation (nonstream + one ParseResult per strategy)
                                   │
                          results.py ── results/E-<version>.json ──► matrix.py ──► site/_build/index.html
```

### Process model

- **The main env** (`uv sync`, `.venv/`) runs the CLI, runner, checks, validation, probe and matrix. It never imports an engine.
- **Each engine runs in its own interpreter**, `.venvs/<engine>/bin/python` (`Scripts\python.exe` on Windows), built by `scripts/engines/<engine>.sh`. `$CANITOOLCALL_<ENGINE>_PYTHON` overrides it. The runner starts `python -m canitoolcall.adapters.worker <engine>` there with `PYTHONPATH=<repo>/src`, so canitoolcall is **not installed** into engine venvs.
- **Some modules must therefore import with the standard library only**: `canitoolcall/__init__.py`, `fixtures.py` (it imports jsonschema lazily, inside `validate`), `chunking.py`, `results.py`, `adapters/__init__.py`, `adapters/base.py`, `adapters/worker.py`, and every `adapters/<engine>.py` at module level. Engine imports go inside methods. `test_worker_starts_in_engine_env` checks the core modules in each engine env that is built.
- **One worker process serves a whole run.** It speaks JSON lines: `hello`, `replay` and `shutdown`. The full protocol is in [`adapters/worker.py`](../src/canitoolcall/adapters/worker.py). A harness failure answers `{"ok": false, "error": traceback}`, and the worker keeps serving.
- **The compiled harnesses** (llama.cpp in C++, Ollama in Go) are long-lived processes that their Python adapter starts. They speak JSON lines too: one process per run, never one per fixture.
- **No GPU is used.** The runner starts SGLang workers with `CUDA_VISIBLE_DEVICES=-1`, replacing any value your shell exports, because SGLang otherwise takes CUDA-only imports such as `flashinfer` that the CPU-only env lacks. Pass `--env CUDA_VISIBLE_DEVICES=<ids>` to opt out. If you start a worker by hand, set the variable yourself.

### Local build directories

Both are gitignored.

- `.venvs/<engine>/` holds the engine venvs.
- `.engines/<engine>/` holds checkouts, unpacked wheels and harness builds. `.engines/gguf/<org>--<model>.vocab.gguf` holds the vocab-only GGUFs made by `scripts/engines/gguf_vocab.sh`, which needs the llama.cpp checkout from `scripts/engines/llamacpp.sh`. The llama.cpp and Ollama adapters share them.

## Why token ids come first

Engines stream **tokens**, and special tokens are atomic. Splitting a special token by character gives failures no real server can produce, and re-encoding text is lossy (`mistral_common` never maps the text `[TOOL_CALLS]` to its control token). So:

1. Fixtures carry `output_token_ids` and a `tokenizer` pin whenever the source allows it ([spec](../spec/README.md#token-ids-come-first)).
2. `Adapter.units(raw)` returns those ids, or the engine tokenizer's encoding of `raw_output` as a fallback.
3. `chunking.split` groups the ids. The [default strategies](../spec/README.md#chunking-strategies) are seeded and give the same groups on every machine. `special` needs `Adapter.special_token_ids`. If that returns `None`, the worker records the strategy in the case's `skipped_strategies` instead of guessing.
4. The adapter turns each id group into a text delta with **the engine's own detokenizer**, then calls the engine's streaming parser.

`char:<seed>` is an opt-in stress strategy. It cannot be expressed as token groups, so it needs an adapter's optional text path (`supports_text_deltas = True` and `parse_stream_text`), and is recorded as skipped otherwise. Its rows are reported but never count toward a status.

## Module map

Under `src/canitoolcall/`:

| Module | What it does |
|---|---|
| `cli.py` | The `canitoolcall` command: `run`, `probe`, `matrix`, `lookup`, `mcp`, `validate`, `engines` |
| `fixtures.py` | Loads, validates and digests fixtures and `family.json` |
| `chunking.py` | Seeded chunking strategies |
| `adapters/base.py` | The `Adapter` base class, `ReplayInput` and `Support` |
| `adapters/__init__.py` | The `ENGINES` registry and the lookup of each engine's interpreter. `run --engine` also accepts `package.module:Class` |
| `adapters/worker.py` | The JSON-lines worker that runs one adapter inside its engine's interpreter |
| `adapters/<engine>.py` | One adapter per engine. Its docstring lists the engine functions it calls |
| `runner.py` | Starts the worker, replays the fixtures, applies the checks and writes the results file |
| `checks.py` | The eight checks, the comparison policy and the case status |
| `results.py` | The result data model, reason codes and OpenAI-style stream accumulator |
| `matrix.py` | Builds the static site and `matrix.json` from results files |
| `breakdowns.py` | Per-scenario and per-mode tables for model pages |
| `badges.py` | shields.io badge JSON from the same matrix |
| `mismatch.py` | Prefilled "Report a mismatch" issue links |
| `lookup.py` | Answers `canitoolcall lookup` from a `matrix.json` file or URL |
| `mcp_server.py` | The stdio MCP server: lookup tools and, unless `--lookup-only`, `probe` |
| `probe.py` | The live probe of an OpenAI-compatible server |
| `probe_summary.py` | The minimal probe summary that is safe to share |
| `probe_redaction.py` | Output filtering shared by the probe and the GitHub Action |
| `pytest_plugin.py` | The pytest plugin for engines that run the fixtures in their own CI |

## Adapter contract

Every adapter must follow these ten rules. Each one exists because an adapter gave wrong results without it. Code comments cite the rules by number, so do not renumber them.

1. **Token ids first**: see [Why token ids come first](#why-token-ids-come-first).
2. **Engine detokenization:**
   - **vLLM:** call `parser.adjust_request(request)` first, since many parsers force `skip_special_tokens=False` there. Then detokenize with the v1 `IncrementalDetokenizer` (`from_new_request(tok, SimpleNamespace(request_id, sampling_params=req.to_sampling_params(4096, {}), prompt_token_ids, prompt_embeds=None))`, then `.update(ids, False)` and `.get_next_output_text(finished, delta=True)`). Never use `tok.decode`: vLLM's `MistralTokenizer` keeps `[TOOL_CALLS]`/`[ARGS]` even when `skip_special_tokens=True`.
   - **vLLM Rust:** `vllm-rs` detokenizes. The adapter only sends ids over gRPC, one update per id group.
   - **SGLang:** when tools are present, detokenize with `skip_special_tokens=False`.
   - **llama.cpp and Ollama:** render only the harness's `preserved_tokens` as text, from a **vocab-only GGUF** made by `convert_hf_to_gguf.py --vocab-only`, using `common_token_to_piece(vocab, id, special = id ∈ preserved_tokens)`. **Never** approximate GGUF CONTROL tokens with HF `special` flags: that is wrong for Gemma 4's `<|"|>`.
   - **mlx-lm:** the tokenizer's own `StreamingDetokenizer` (`tokenizer.detokenizer`, picked from `tokenizer.json`'s decoder): `add_token` per id, then `last_segment`. At a `stop` finish the stop token is never added (`finalize` only), as `ResponseGenerator._generate` does.
3. **Serving-layer entry points:**
   - **vLLM:** `ParserManager.get_parser(...)` gives the parser class. Non-streaming: `p.parse(text, request, enable_auto_tools=True, model_output_token_ids=ids)`. Streaming: `p.parse_delta(delta_text, delta_ids, request, prompt_token_ids=prompt_ids, finished=…)`. **`prompt_token_ids` is required**; without it `reasoning_ended` is never set and calls come out as content.
   - **vLLM Rust:** `POST /v1/chat/completions` on a real `vllm-rs serve` process, with and without `stream`.
   - **SGLang:** run `ReasoningParser` first, then `FunctionCallParser` on the normal text. At finish, call `parse_stream_end` on the reasoning parser, and `parse_stream_segments` with `finished=True` and the finish reason on the tool parser.
   - **llama.cpp:** re-parse the accumulated text with `is_partial=true` after each chunk, then `compute_diffs`, exactly like `llama-server`.
   - **Ollama:** `ParserForName`, `Init` once, then `Add(chunk, done)`, as `server/routes.go` does. For a model on the Go template route, `thinking.Parser` and then `tools.Parser`, both set up from that template.
   - **mlx-lm:** run the real `APIHandler.do_POST` for `/v1/chat/completions`, so `handle_completion` (its `TextStateMachine` and `ToolCallFormatter`) runs unmodified. Only the token source is replaced: a stand-in generator calls the real `ResponseGenerator._tokenize` (prompt and initial `reasoning`/`normal` state) and `_make_state_machine`, then yields one `Response` per id group. `stream: false` runs the same per-token loop. The parser is whatever `mlx_lm.utils.load_tokenizer` selects for the repo.
4. **Prompt context.** Build `prompt_token_ids` from the reference model's chat template with the fixture's tools and `add_generation_prompt=True`. `ReplayInput.generation_prompt` covers pre-filled reasoning openers such as `<think>\n`.
5. **Stop tokens.** `raw_output` ends **before** the stop token (`ReplayInput.stop_tokens`, from `generation_config.json`). If an engine needs the stop token in the text (SGLang's gpt-oss detector needs `<|call|>`), the adapter re-appends exactly what that engine's server would keep, and records it in `parser_config`. Fixtures tagged `truncated` were cut by `max_tokens`: the model emitted no stop token, so adapters never append one for them (`ReplayInput.truncated`) and replay the finish as `finish_reason: "length"`.
6. **Engine exceptions are outcomes.** Catch them and return `ParseResult(exception="Type: msg")`. Raise only for harness problems; the runner records those as `error`.
7. **Pin everything.** `parser_config(raw)` records the tool/reasoning parser names, template source + sha256, `enable_thinking`/`reasoning_format`, tokenizer mode and repo@revision. For llama.cpp, the template **source** matters: the current HF DeepSeek-V3.1 template fails where llama.cpp's own `models/templates/` copy works.
8. **Stream accumulation** is OpenAI-client style. Concatenate content and reasoning deltas, and merge tool-call deltas by `index`: argument fragments are concatenated into `arguments_raw`. The name comes from the first delta that carries it. If an engine sends the name again in later deltas, adapters follow openai-python's `accumulate_delta`, which concatenates the fragments, so a repeated name shows up in results the way a real client would see it.
9. **`supports(family, model)` is honest and cheap.** If the engine has no parser for a model version (for example, SGLang 0.5.20 had none for DeepSeek-V4.1), return `Support(False, reason, code)`, where `code` says which gap it is (spec/README.md, "Unsupported reason codes"). The runner reports `unsupported` with both.
10. **Offline by default.** Tokenizers and templates are fetched once into the HF cache at pinned revisions (config and tokenizer files only, never weights). Tests set `HF_HUB_OFFLINE=1` when the cache is warm. Full runs should pass `--env HF_HUB_OFFLINE=1` too: some tokenizer paths (vLLM's Mistral mode) list repo files over the network even at a pinned revision, and bulk runs then hit Hub rate limits.

### Replay conditions

A fixture can state conditions with the optional `assumes` and `finish` fields. Their meaning and validation are in the [spec](../spec/README.md#replay-conditions-and-generation-termination).

- `supports_replay(raw: ReplayInput) -> Support` narrows `supports(family, model)` for one replay. The worker keeps a family refusal, then calls it before asking for units, a parse or the parser configuration. It never sees expected answers and is never a scored check.
- In rule 5, `stop_tokens` is the family's list of **candidate** stops. An explicit `finish` names the token that ended this output, and `finish: length` forbids appending any stop. Without `finish`, each engine's default stays as rule 5 describes.
- SGLang and llama.cpp implement explicit `finish`. The other adapters decline it. No adapter implements `stop_token_ignored`.

### Checks

The checks, statuses and whitespace policy are defined in the spec: [Checks](../spec/README.md#checks) and [Normalization policy](../spec/README.md#normalization-policy-soft-v1).

## Engine pins

| Engine | Pin | Env | Notes |
|---|---|---|---|
| vllm | 0.36.0 | `.venvs/vllm` (py3.12; manylinux aarch64 wheel unzipped under `.engines/vllm/`, added via `.pth`; CPU torch) | `ParserManager` path of the Python frontend (the default; `vllm_rust` covers the Rust one); the Harmony path uses `is_harmony`; `tokenizer_mode='mistral'` for Mistral |
| vllm_rust | 0.36.0 | `.venvs/vllm_rust` (the vLLM wheel without its dependencies, plus grpcio-tools and huggingface-hub) | the `vllm-rs` server, opt-in in this release (`VLLM_USE_RUST_FRONTEND=1`, or `auto` when it supports the setup); a gRPC endpoint in the adapter replays the output ids. Linux only |
| sglang | 1.0.1 | `.venvs/sglang` (same unzip + `.pth` approach) | text parsers, except DeepSeek-V4/V4.1, whose output token ids go through sgl-deepseek-recipe (`serving_deepseek_recipe.py`; no `char:*` path); Kimi-K3 streams on its own wire (`kimi_k3_wire.py`: a tool call opens with empty arguments) but is still parsed by the text parsers; the gpt-oss detector needs `<|call|>`; 1.0.0 removed the tool-call parser names `qwen25` and `glm45` (use `qwen` and `glm`) |
| llamacpp | `a25c9865` | `.engines/llamacpp/` clone + harness build (cmake, ~16 s); `.venvs/llamacpp` for `convert_hf_to_gguf.py`, plus a fallback converter env `.engines/llamacpp/convert-tf5` (llama.cpp's requirements with transformers 5.17.0) for repos whose tokenizer files the pinned transformers 4.57.6 cannot read; each GGUF's `.vocab.json` sidecar records which env built it | batch JSON-lines mode; exact vocab-GGUF detokenization; pin the template source; one token per streamed event |
| transformers | 5.27.1 | `.venvs/transformers` | supported only where the Hub repo ships `response_template` (Gemma 4, Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen4-35B-A3B today; for Qwen4 the template and the tokenizer come from the repo's `tokenizer-compat/` folder; the template is read at the adapter's pinned revision, the tokenizer and chat template at the fixture's pin; `tokenizer.json` must be byte-identical at the two and `tokenizer_config.json` equal apart from `chat_template`/`response_template`, and the chat templates are not compared); one token per streamed event. The parser gets token ids for the prompt and the output, as `transformers serve` does since 5.25.0, so a control token is a delimiter only when it arrives as its own id (the opt-in synthetic `char:*` strategies still use the text-mode parser, where a spelled-out control token matches) |
| ollama | 0.40.26 | `.engines/ollama/` clone at the commit of tag v0.40.26 + `go build` (Go version from Ollama's `go.mod`, via `GOTOOLCHAIN`) | the route comes from `harnesses/ollama/routes.json`: a built-in parser or the library's Go template with `tools.NewParser`; llama-server's native chat and the MLX runner are not covered; `ollama.sh` downloads the Go templates by digest; reuses the vocab GGUFs; one token per streamed event |
| mlx_lm | 0.32.2 | `.venvs/mlx_lm` (py3.12, mlx 0.32.4). macOS arm64 uses the Metal wheel. Linux installs `mlx-lm[cpu]` (the `mlx-cpu` wheels); the nightly runs that path on Linux x86_64. Where mlx has no wheel or does not import, `mlx_lm.sh` exits 3, removes the venv, and the nightly skips the engine, so it shows as not set up. | `mlx_lm.server` imports `mlx.core`, so mlx must import even though no model runs. Parsers come from `load_tokenizer`'s selection per repo: none for gpt-oss, DeepSeek or Llama, and none for Mistral repos that ship no HF chat template. One `Response` per generated token, so only `token` (and the non-streaming parse) are realistic; `one`, `special` and `rand:*` are synthetic |

## Known fidelity limits

A replay verdict says what the engine's parser does with one known output. Read results with these limits in mind. Results that a limit below puts in doubt are labelled [disputed](../spec/README.md#disputed-results-15) and left out of every headline.

- **No systematic comparison with live engines.** Adapters mirror each server's code path from its pinned source, but no set of offline verdicts has been compared with a running engine and real weights. A replay failure is evidence about the parser, not a measured failure rate.
- **llama.cpp: the server's grammar is not applied.** When a request has tools, `llama-server` can constrain sampling with a grammar built from the chat template. The harness feeds the fixture's tokens straight to the parser. Some fixtures are therefore outputs that a live server would not let the model produce, and users may see a different symptom, or none. On 2026-12-22 a modified copy of the harness (not in this repository) applied the grammar at the pin. Of the 35 failing cases that raise for DeepSeek-V3-0324 (16), Mistral-Small-3.2 (9) and Mistral-7B-v0.3 (10), 34 contained a token the grammar rejects. On the other, `mistral/vllm-v3-malformed-not-json`, the grammar check itself stopped with an error. Llama 3.3 has no such grammar, so its exceptions are reachable, and so are the failing Qwen3 cases. Other models were not checked.
- **Ollama: each model follows the route of its library build on one date.** [`harnesses/ollama/routes.json`](../harnesses/ollama/routes.json) records the route for 44 library tags: the manifest digest, the parser and renderer in the config, the Go template digest, the hash of the GGUF's chat template and the route. `scripts/engines/ollama_routes.py` makes it from registry manifests, configs, templates and GGUF headers, never weights. Ollama's own selection functions, copied unchanged from the pinned source, make the decision. Tags move, so the table describes the builds read on its `read_on` date. A GGUF from elsewhere, or a changed `TEMPLATE` or `OLLAMA_GO_TEMPLATE`, can take another route. What follows from the table:
  - **Go template route:** Qwen3, Qwen3-Thinking-2507, DeepSeek-V3.1, Llama 3.3, Mistral-7B-v0.3, Mistral-Small-3.2 and Magistral-Small-2506 are replayed with Ollama's `tools` and `thinking` parsers and the library's template. The code that joins the two parsers is a copy of a few lines of `ChatHandler`, not a call to it. The harness renders the template for one placeholder user message, only to learn whether the prompt opens a thinking block. Stop strings from the library model's parameters are not applied.
  - **llama-server's native chat:** the three Qwen3-Instruct-2507 tags. Not replayed, so `unsupported`.
  - **Cloud only:** GLM-5.3, Kimi-K2.6, Kimi-K3, DeepSeek-V4-Pro and Nemotron-3-Ultra have only a `:cloud` tag. No local parser sees the output, so `unsupported`.
  - **Llama 4:** its Go template asks for JSON calls, and our Llama 4 fixtures are pythonic. Scoring them would blame the parser for a format Ollama does not ask for, so `unsupported`.
  - **No tag we could match to the checkpoint:** `unsupported`, except GLM-4.7 and Ministral-3-14B-Reasoning. Those are replayed with the parser the library sets for GLM-4.7-Flash and Ministral-3.
  - **Shared evidence:** Devstral-Small-2 takes the Go template route and Magistral-Small-2509 has no tag, but their shared results come from a Ministral-3 replay with `ministral`. Nemotron-3-Ultra is cloud only, but its shared results come from a Nemotron-3.5-Lightning replay. All three are disputed.
  - **At the earlier pin, `7af39318`,** Qwen3 was replayed with `qwen3`/`qwen3-thinking` and DeepSeek-V3.1 with `deepseek3`, which those library models do not select. Those results are disputed.
  - The `tools` parser builds arguments from a Go map, so their key order varies from run to run. The checks ignore key order.
- **Ollama: the MLX runner is not covered.** Ollama runs safetensors models on its own MLX runner, not on llama-server. It selects its `glm-5.3` and `deepseek-v41` parsers only for such models, so safetensors imports of GLM-5.3 and DeepSeek-V4.1 are not replayed, and both models are `unsupported`. At the earlier pin, `7af39318`, the adapter replayed GLM-5.3 with the `glm-4.7` parser, which Ollama did not select for it. Those four results are disputed.
- **Only the parsing path runs.** No engine's network server, scheduler, sampling or guided decoding is exercised.
