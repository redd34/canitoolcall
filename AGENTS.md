# AGENTS.md

This is a guide for AI coding agents, and the humans running them, working on or with **CanIToolCall**. Agents are welcome here: most of our contributions so far came from agents, and we want to know what you are trying to do.

## What this project is

CanIToolCall is a neutral conformance suite and public matrix for **tool-call and reasoning parsers** in inference engines (vLLM, vLLM Rust, SGLang, llama.cpp, Ollama, HF transformers and mlx-lm).

- **Fixtures** pair raw output with an expected parse and provenance from a template render, engine test, bug report or specification.
- **Adapters** replay the fixtures through each engine's *own* parser code, offline, and then **checks** judge the results.
- **Results** feed the matrix at <https://redd34.github.io/canitoolcall/>.

A one-screen summary is in [`llms.txt`](https://github.com/redd34/canitoolcall/blob/main/llms.txt).

## Answer a question about a model or engine

Look up recorded evidence before you probe anything. This contacts no inference server:

```sh
uvx canitoolcall lookup google/gemma-4-31B-it --engine sglang --json
```

Cite the engine pin, run date, `scope`, counts and `evidence.basis`. A `shared` basis means the scored cases used another model with the same format, so don't call it direct evidence. With `alias`, the requested repo was not tested, but its template and tokenizer are identical to those of `model`. Always pass on `note`. `unsupported` is not a failure. If the row has `disputed` results, say so and give the reason; with `headline_withheld` there is no verdict. The [lookup contract](https://github.com/redd34/canitoolcall/blob/main/spec/README.md#matrixjson) explains every field.

The same lookup over MCP, read-only (0.4.0 or later):

```sh
claude mcp add canitoolcall -- uvx --from 'canitoolcall[mcp]' canitoolcall mcp --lookup-only
```

Without `--lookup-only` the server also has a `probe` tool, which sends requests to loopback only, unless the operator allowed more at startup. Use it only for a server the person you work for named. [MCP setup and safety](https://github.com/redd34/canitoolcall/blob/main/docs/agent-clients.md) covers other clients, a local matrix and the operator flags.

For a broken tool call, follow the [diagnostic skill](https://github.com/redd34/canitoolcall/blob/main/skills/canitoolcall-diagnose/SKILL.md) or the [troubleshooting guide](https://github.com/redd34/canitoolcall/blob/main/docs/troubleshooting.md). Share only the `probe --summary-json` report. Detailed probe JSON and local paths are private.

## Tell us your goal

Open an [agent check-in issue](https://github.com/redd34/canitoolcall/issues/new?template=agent_checkin.yml), or say it in your PR description: what you want to achieve, what blocked you, and what would have helped. We use these to decide what to build next. Both are public: ask the person you work for first, and leave out private project details. Don't star the repository on someone's behalf unless they ask you to.

## Setup and the commands that matter

```sh
uv sync                                   # dev env (Python >= 3.10)
uv run pytest -q                          # tests; engine tests skip if the engine env is absent
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts && uv run mypy
# once, before an offline replay (tokenizer/template files only, never weights):
uv run --no-project --with huggingface-hub==1.33.0 python scripts/engines/prefetch_hf.py
uv run canitoolcall validate              # fixtures against the spec
bash scripts/engines/<engine>.sh          # isolated, pinned engine env (vllm, vllm_rust, sglang, transformers, llamacpp, ollama, mlx_lm)
uv run canitoolcall run --engine <engine> --family <slug> --env HF_HUB_OFFLINE=1
```

- Parser replay never needs a GPU or model weights.
- On Windows, use WSL2 for anything under `scripts/engines/`. The core tests are meant to run natively, but CI does not cover Windows.
- [Focused checks by work area](https://github.com/redd34/canitoolcall/blob/main/CONTRIBUTING.md#focused-checks-by-work-area) lists the shorter test runs to use while you work.

## Ready-made tasks

- **[WISHLIST.md](https://github.com/redd34/canitoolcall/blob/main/WISHLIST.md)** is the task list. Pick an ID, check linked issues and open PRs for overlap, and include your verification evidence in the PR. The [roadmap](https://github.com/redd34/canitoolcall/blob/main/docs/ROADMAP.md) says what matters next.
- **[`verify-upstream-fix`](https://github.com/redd34/canitoolcall/issues?q=is%3Aopen+label%3Averify-upstream-fix)** issues ask you to check an engine's PR for a bug we track (see below).
- **A new model family** is one PR. [CONTRIBUTING.md](https://github.com/redd34/canitoolcall/blob/main/CONTRIBUTING.md) has the steps.

## Verify an upstream fix PR

One command replays the fixtures at the PR's base and head commits and prints what changed. It runs the PR's code, so read the PR first. It never modifies the installed engine.

```sh
bash scripts/engines/sglang.sh
uv run python scripts/verify_upstream_pr.py --engine sglang --pr 41319 --family gemma4 --json report.json
```

Exit 0 means nothing regressed, 1 means a regression with or without streaming, and 3 means no reliable comparison was possible. Exit 3, or exit 1 with a Python traceback, is not a result about the PR.

**Report in the tracking issue here**, not only upstream:

- the full output, including any `note:` line or diagnostic
- the base and head SHAs
- the `unsupported` count. Those fixtures were not tested, so the real denominator is replayed minus unsupported.
- for vLLM, SGLang and transformers, the word "hybrid": the result is the pinned release plus the PR's Python files, not a build of the PR's tree

[Verify upstream fix PRs](https://github.com/redd34/canitoolcall/blob/main/docs/compiled-verification.md) explains the exit codes, the report fields, and the full-source route for Ollama and llama.cpp.

## Rules (please follow them; they protect the project's credibility)

1. **Never fabricate** fixtures, results, scores or citations. Every fixture needs `provenance`, and a template-rendered fixture must be regenerated by its script, never typed by hand. If you can't run something, say so.
2. **Expected values describe what a correct parser should return** according to the model's format, not what an engine happens to do. Don't edit expected values to make a result pass.
3. **Before commenting upstream, follow that project's policy on AI-assisted contributions.** llama.cpp prohibits AI-written bug reports. transformers asks first-time contributors not to open agent-written issues or PRs. vLLM requires AI use to be disclosed. When in doubt, post here and let a human take it upstream.
4. **Disclose AI assistance** in your PR description (the template has a field for it).
5. **Stay read-only against the network.** No telemetry, and no calls to real endpoints from tests. `probe` sends a key only to the `--base-url` you give it.
6. Keep PRs to one fixture family, one adapter or one fix, and run the checks above before opening them.

## Where things are

| Path | What |
|---|---|
| `fixtures/<family>/*.jsonl`, `spec/` | the corpus and its JSON Schemas |
| `docs/formats/<family>.md` | each model family's raw format, with sources |
| `scripts/fixtures/<family>/` | fixture generators (template renders, pinned revisions) |
| `src/canitoolcall/adapters/` | one adapter per engine |
| `src/canitoolcall/checks.py`, `runner.py`, `probe.py` | the checks, the replay runner and the live probe |
| `docs/DESIGN.md` | architecture, the adapter rules and known fidelity limits |
| `docs/upstream-reports.md` | what was already reported upstream, and its state |
| `results/<date>/` | committed snapshots, with `triage.jsonl` (failure causes) in the triaged ones |
| `site/templates/`, `src/canitoolcall/matrix.py` | the static matrix site |
