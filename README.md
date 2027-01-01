# CanIToolCall

<!-- mcp-name: io.github.redd34/canitoolcall -->

[![PyPI](https://img.shields.io/pypi/v/canitoolcall)](https://pypi.org/project/canitoolcall/)
[![Python](https://img.shields.io/pypi/pyversions/canitoolcall)](https://pypi.org/project/canitoolcall/)
[![CI](https://github.com/redd34/canitoolcall/actions/workflows/ci.yml/badge.svg)](https://github.com/redd34/canitoolcall/actions/workflows/ci.yml)
[![Nightly matrix](https://github.com/redd34/canitoolcall/actions/workflows/nightly.yml/badge.svg)](https://github.com/redd34/canitoolcall/actions/workflows/nightly.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Will your inference engine parse your model’s tool calls correctly, streaming included?** CanIToolCall feeds raw model-format output through each engine’s own parser and compares the result with the calls, content and reasoning it should return.

[Browse the matrix](https://redd34.github.io/canitoolcall/) · [Matrix JSON](https://redd34.github.io/canitoolcall/matrix.json) · [Roadmap](docs/ROADMAP.md) · [Pick a task](WISHLIST.md)

[![Find a model in the December 17 matrix. Gemma 4 parallel calls on SGLang 1.0.0 show one failure and two passes.](https://raw.githubusercontent.com/redd34/canitoolcall/main/docs/img/matrix.png)](https://redd34.github.io/canitoolcall/)

*Screenshot from December 17, 2026. The live matrix is newer.*

<a id="using-it"></a>

## Two commands

### 1. Look up recorded parser results

```sh
uvx canitoolcall lookup google/gemma-4-31B-it --engine sglang
```

This reads the published matrix and contacts no inference server. Add `--json` for scripts.

- **Shows:** how one pinned engine version’s parser handled our stored inputs, and when.
- **Does not show:** anything about your own server.

<a id="probe-a-live-server"></a>

### 2. Test your own server

```sh
uvx canitoolcall probe --base-url http://localhost:11434/v1 --model qwen3:8b
```

This sends 22 requests to the server you name. The example is a local Ollama, but any OpenAI-compatible API works. See the [probe guide](docs/probe.md).

- **Shows:** whether the replies were usable tool calls, with and without streaming.
- **Does not show:** which part failed. Model, chat template, settings and parser are tested together, and a second run can differ.

## Pick your path

- **Your tool call broke:** start from the symptom in [troubleshooting](docs/troubleshooting.md).
- **You want to know if it was the parser or the model:** [replay the captured reply](docs/replay.md) from a checkout with `canitoolcall replay` (vLLM and SGLang).
- **You are about to upgrade an engine:** [compare the two versions](docs/comparing-versions.md) from a checkout with `canitoolcall compare`.
- **You maintain an engine:** [run the fixtures in your own tests](docs/pytest-integration.md).
- **You are an AI agent, or you use one:** [connect the lookup-only MCP server](docs/agent-clients.md).

## Why this exists

The same model can call tools correctly on one server and break on another. The model writes its calls as raw text with special markers. Each engine has its own parser that turns this text into the `tool_calls`, `content` and `reasoning_content` your app receives. When a parser drops arguments or leaks markers, it looks as if the model is bad at tool calling.

```mermaid
flowchart LR
    M["Model<br/>writes raw text with<br/>format markers"] --> P["Inference engine's<br/>tool-call parser<br/>(vLLM, vLLM Rust, SGLang, llama.cpp,<br/>Ollama, transformers, mlx-lm)"]
    P --> R["OpenAI-style response<br/>tool_calls · content ·<br/>reasoning_content"]
    R --> A["Your app or agent"]
    C(["CanIToolCall"]) -. "tests this step,<br/>offline" .-> P
    classDef focus stroke-width:3px,stroke:#d9480f
    class P focus
```

Benchmarks such as BFCL measure how well a *model* chooses tools. CanIToolCall checks whether the *engine* parses what the model wrote.

For example, SGLang 1.0.0 parsed [three Gemma 4 weather calls](docs/gemma4-streaming.md) correctly without streaming, but its stream merged them into one broken call. SGLang 1.0.1 (PyPI, 2026-12-19) fixed it.

<a id="what-we-found"></a>

## Latest results

The [January 1 snapshot](results/2027-01-01/README.md) covers 662 fixtures across six engines, replayed on macOS. This table is that snapshot. vLLM Rust is not in it. The [live matrix](https://redd34.github.io/canitoolcall/) is replayed every night on Linux and includes it.

<!-- BEGIN generated:results-table (uv run python scripts/coverage_facts.py) -->
| Engine | Version | Pass | Soft pass | Fail | Error | Unsupported |
|---|---|---:|---:|---:|---:|---:|
| vLLM | 0.36.0 | 397 | 101 | 162 | 0 | 2 |
| SGLang | 1.0.1 | 381 | 91 | 158 | 0 | 32 |
| llama.cpp | a25c9865 | 322 | 69 | 145 | 0 | 126 |
| Ollama | 0.40.26 | 304 | 41 | 49 | 0 | 268 |
| HF transformers | 5.27.1 | 68 | 28 | 22 | 0 | 544 |
| mlx-lm | 0.32.2 | 200 | 113 | 46 | 0 | 303 |
<!-- END generated:results-table -->

- [`Soft pass` and `Unsupported`](https://github.com/redd34/canitoolcall#what-it-checks) are defined below.
- Compare engines only on fixtures both support.
- The 582 failing cases are not 582 bugs. Some are policy differences, and several can share a root cause. Triage is pending.
- A family result can hide a model’s result. On Ollama, all 17 DeepSeek-V3.2 cases are unsupported.
- 50 of these results are [disputed](spec/README.md#disputed-results-15). The table counts them as replayed. The live matrix leaves them out.
- Ollama and llama.cpp rows have [known limits](https://github.com/redd34/canitoolcall#coverage-limits).

The latest root-cause analysis is the [November 15 triage](results/2026-11-15/triage.jsonl), for [five engines](results/2026-11-15/README.md), with older versions of vLLM, SGLang, Ollama and transformers.

### Reported upstream

[Upstream reports](docs/upstream-reports.md) lists the engine bugs we reported and their state. [Outside use](docs/outside-use.md) lists where others used our fixtures or findings.

## How it works

```mermaid
flowchart TB
    T["Official chat-template<br/>renders"] --> F
    E["Engine test-suite<br/>cases"] --> F
    B["Public bug<br/>reports"] --> F
    F["Fixture (662 total, each with provenance)<br/>raw output · token ids · tools · expected parse"]
    F --> N["Parse once,<br/>non-streaming"]
    F --> K["Stream it, split 8 ways<br/>one · special · token · 5 seeded random"]
    N --> P["Each engine's own parser code<br/>vLLM · vLLM Rust · SGLang · llama.cpp · Ollama · transformers · mlx-lm<br/>pinned versions · offline · no GPU · no weights"]
    K --> P
    P --> CH["8 checks<br/>expected match · graceful errors · stream = non-stream<br/>split invariance · no marker leakage<br/>valid JSON · schema · call order"]
    CH --> RS["Results JSON per engine"]
    RS --> MX["Matrix site<br/>rebuilt nightly"]
    RS --> TR["Triage with a<br/>repro command per failure"]
```

1. **Fixtures** pair raw output and the offered tools with the expected parse. The raw output is rendered from official templates, taken from engine tests, or quoted from bug reports and specifications. None is our own recording of a live model.
2. **Replay** runs each fixture through the engine’s **own parser code**, offline, without a GPU or model weights.
3. **Checks** compare each parse with the expected result and with the other parses.

### What it checks

The eight stream splits group **token IDs**, because engines never split a token. vLLM and SGLang can send several tokens in one event. The other engines normally send one, so for them only the one-token split counts.

| Check | Passes when |
|---|---|
| `expected_match` | the parse equals the fixture's expected content, reasoning and tool calls (arguments compared as parsed JSON) |
| `expected_error` | truncated or malformed output fails gracefully, in one of the accepted ways |
| `stream_equals_nonstream` | every streamed result equals the non-streaming one |
| `split_invariance` | the result does not depend on where the stream was split |
| `no_leakage` | no format marker (`<tool_call>`, `[TOOL_CALLS]`, …) leaks into content, reasoning or arguments |
| `arguments_json` | every `arguments` string is a JSON object |
| `arguments_schema` | the arguments validate against the tool's JSON Schema, and the name is one of the offered tools |
| `parallel_order` | parallel calls come back complete and in order |

A case gets its worst status: `fail` > `error` > `soft pass` > `pass`.

- **`soft pass`**: only whitespace differs, or streaming [recovers different text](docs/formats/recovery.md) from malformed output but the same calls.
- **`error`**: our harness failed, not the engine.
- **`unsupported`**: the case could not be replayed at that pin. The result records [why](spec/README.md#unsupported-reason-codes).
- **`disputed`**: we doubt that the result describes a real server. It is shown with its reason and [left out of the counts](spec/README.md#disputed-results-15).

The [spec](spec/README.md) has the exact rules.

## Reading a lookup

- **Version and date.** Check `engine_version` and `run_at`. Your version may behave differently.
- **Scope.** A model row covers the fixtures that list that model. A family row, or a “partial match”, gives no verdict on your exact model.
- **Same template.** If your model was not tested but has the same chat template and tokenizer files as a tested one, lookup shows that model's results, as `shared`, and says so.
- **Evidence.** `direct` means this model was replayed. `shared` means another model with the same format was. `mixed` is both. `unscored` means no verdict.
- **Counts.** One failing case makes the whole row `fail`. The `Failing` line names the first five, and the result link shows all of them.
- **Disputed.** `disputed` lists results left out of the counts, and why. If they would change the status, the row has no verdict. Release 0.4.0 does not print this field and shows such a row as `unsupported`.

Lookup exits 0 even when the status is `fail`, so scripts must read the JSON. See the [lookup contract](spec/README.md#matrixjson).

<a id="mcp-setup"></a>

**Over MCP.** `uvx --from 'canitoolcall[mcp]' canitoolcall mcp --lookup-only` starts a read-only server. [Agent client setup](docs/agent-clients.md) covers clients, the optional `probe` tool and its security rules.

## Families and engines

- **Model families:** `qwen3-hermes`, `qwen3-xml`, `gpt-oss`, `deepseek`, `kimi`, `glm`, `minimax`, `llama`, `mistral`, `gemma4`, `nemotron`, `seed-oss` and `qwen4`. Each has format notes with their sources in [`docs/formats/`](docs/formats/README.md).
- **Engine pins in this checkout**

  | Engine | Version |
  |---|---|
  | vLLM | 0.36.0 (Python frontend, the one plain `vllm serve` uses in this version) |
  | vLLM Rust | 0.36.0 (Rust frontend; Linux only; `vllm serve` uses it only with `VLLM_USE_RUST_FRONTEND=1` or `auto`; not in the committed snapshot) |
  | SGLang | 1.0.1 |
  | llama.cpp | `a25c9865` |
  | HF transformers | 5.27.1 |
  | Ollama | 0.40.26 (built-in and Go template parsers) |
  | mlx-lm | 0.32.2 (needs mlx: macOS arm64, or Linux through the `mlx-cpu` wheels) |

On vLLM's main branch the default is now `auto`, which sends many text-only models to the Rust frontend. [What changes for your model](docs/vllm-rust-frontend.md) lists the differences we measured and how to opt out.

[`docs/DESIGN.md`](docs/DESIGN.md) explains how each adapter runs its engine's parser.

### Replay the offline suite

You need a checkout. Each engine gets its own environment:

```sh
git clone https://github.com/redd34/canitoolcall && cd canitoolcall
uv sync
bash scripts/engines/vllm.sh           # builds .venvs/vllm (pinned; CPU only; no weights)
uv run canitoolcall run --engine vllm   # writes results/vllm-<version>.json
uv run canitoolcall matrix              # renders site/_build/index.html from results/*.json
```

`canitoolcall matrix --results results/2027-01-01` renders the [six-engine snapshot](results/2027-01-01/README.md) offline.

## For engine maintainers: vendor the fixtures

`pip install canitoolcall` includes the fixtures, schemas and a pytest plugin that stays inactive until a test asks for it. Follow the [pytest guide](docs/pytest-integration.md) and test streaming too. Check each fixture’s `provenance.license` before you copy it: the MiniMax M3 fixtures [are not Apache-2.0](#license).

For other languages, read [`fixtures/`](fixtures/)`<family>/*.jsonl`. Stream `output_token_ids` through your own detokenizer and parser, then compare with `expected`. Do not re-encode `raw_output` when IDs are present, because that can lose information.

Each failure’s page in the matrix has a diff, the parser configuration and a command that replays that fixture.

## Coverage limits

- Offline replay has not been compared systematically with live engines.
- Ollama results describe the Ollama library’s build of a model. Other builds can use another parser. Results at `7af39318` for Qwen3 and DeepSeek-V3.1, and all results for Devstral-Small-2 and Magistral-Small-2509, used built-in parsers that the library models do not select. Nemotron-3-Ultra has only a cloud build there, so its Ollama results, shared from Nemotron-3.5-Lightning, do not apply to it.
- llama.cpp replay does not apply the server’s tool grammar, so some failing inputs could not occur on a live server.
- Results that these two limits put in doubt are labelled [disputed](spec/README.md#disputed-results-15).
- The llama.cpp pin dates from September 2026.
- The MiniMax M3 fixtures cover the template’s default thinking mode only ([#4](https://github.com/redd34/canitoolcall/issues/4)).
- Hosted providers are not in the matrix. You can [probe one](docs/probing-providers.md).

## FAQ

**Which names does lookup accept?** A Hugging Face repository ID or a family slug such as `qwen3-hermes`. For part of a model name, an Ollama tag (`qwen3:8b`) or most quantized builds, lookup gives no result but lists the repository IDs it could mean. For an unknown model it lists tested relatives, which are not a result for that model. For Qwen3, DeepSeek-V3.1, Devstral-Small-2, Magistral-Small-2509 and Nemotron-3-Ultra on Ollama, read the [coverage limits](https://github.com/redd34/canitoolcall#coverage-limits) first.

**Can I show a badge?** Yes. Copy the [badge](spec/README.md#badges) snippet from a cell or model page. On a model card, use the model badge. A family badge can overstate what was tested.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [wishlist](WISHLIST.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Agents start with [AGENTS.md](AGENTS.md) or [`llms.txt`](llms.txt).

## Support

- Ask in [Discussions](https://github.com/redd34/canitoolcall/discussions).
- If a result looks wrong, use **Report a mismatch** beside it on the site. It opens a GitHub draft. Leave out private data.
- Star or watch the repository, or see [other ways to help](WISHLIST.md#other-ways-to-help).
- Security problems: [SECURITY.md](SECURITY.md).

## License

The code is Apache-2.0 ([LICENSE](LICENSE)). The fixtures quote material under other licenses, recorded per fixture in `provenance.license`. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the sources and full notices, including the llama.cpp code in `harnesses/llamacpp/replay.cpp`.

**The 28 MiniMax M3 fixtures are not Apache-2.0.** They are under the MiniMax Community License for MiniMax M3, Copyright (c) 2026 MiniMax ([full text](LICENSES/minimax-m3-community.txt)), which grants use for non-commercial purposes. It sets conditions for commercial use and lists prohibited uses. The fixtures are in `fixtures/minimax/m3-render.jsonl` and `fixtures/minimax/m3-truncated.jsonl`, also inside the PyPI package. Each one has the tag `x-m3` and the license ID `LicenseRef-minimax-m3-community`.

**Built with Llama.** The fixture corpus includes Llama 3.3 chat-template renders and short quotes from Meta's Llama 3.3 and Llama 4 prompt-format docs, distributed under the Llama 3.3 and Llama 4 Community Licenses (copies in `LICENSES/`). Llama 3.3 is licensed under the Llama 3.3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. Llama 4 is licensed under the Llama 4 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
