# Contributing to CanIToolCall

Thank you for helping. Most contributions are one of three kinds, and each fits in a single PR:

1. **[Add a model family.](#add-a-model-family-one-pr)**
2. **Add fixtures to an existing family**, for example a new edge case or a regression from a bug report. The [provenance rules](#fixture-provenance-rules) apply.
3. **[Add or update an engine adapter.](#add-an-engine-adapter)**

Looking for something to do? Pick an ID from the [work backlog](WISHLIST.md), and check linked issues and open PRs for overlap before you start. Agents should read [AGENTS.md](AGENTS.md) too, and every PR says whether AI helped.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately, as described in [SECURITY.md](SECURITY.md), not in public issues.

## Development setup

```sh
uv sync                                   # main env: CLI, runner, checks, matrix
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts && uv run mypy && uv run pytest
uv run canitoolcall validate              # fixtures against the spec
```

CI runs the tests on Python 3.10 to 3.14 and the other checks once. It also builds the package and tests the wheel. macOS is tested only on release branches and when a maintainer starts the workflow, so if you have a Mac, your local run helps. GitHub holds workflow runs from a new contributor until a maintainer approves them, so the checks on your first PR may show "waiting". You can run the `ci` workflow in your fork and link that run in the PR.

Engine tests (`@pytest.mark.engine("vllm")`) skip themselves until you build that engine's environment with `bash scripts/engines/<engine>.sh`. The script puts the engine in an **isolated** venv under `.venvs/<engine>/`. Never install vLLM, SGLang or torch into the main env. The scripts need a POSIX system, so use WSL2 on Windows.

Read [`docs/DESIGN.md`](docs/DESIGN.md) for the architecture and [`spec/README.md`](spec/README.md) for the fixture format.

### Focused checks by work area

Use these while you work. Run the full command above before you open the PR. The letters are the ID prefixes in the [backlog](WISHLIST.md).

| Area | Focused check | What to show beyond unit tests |
|---|---|---|
| Site, lookup, docs (E, D) | `uv run pytest -q tests/site tests/core/test_cli.py tests/core/test_doc_links.py` and `uv run python scripts/coverage_facts.py --check` | Build a site with `uv run canitoolcall matrix --results results/2027-01-01 --out site/_build` and follow its model and family links. Also try an older snapshot, whose fixtures no longer match. |
| Checks, runner, nightly, PR verification (Q, N, V) | `uv run pytest -q tests/core/test_runner.py tests/core/test_replay_report.py tests/core/test_validate_nightly.py tests/test_verify_upstream_pr.py tests/core/test_compiled*.py` | Simulate missing or corrupt reports offline. If a check changes published results, [acknowledge them](#when-a-change-alters-published-results). For a verified PR, give [what the verifier page asks for](docs/compiled-verification.md#read-the-result). |
| Probe, MCP, pytest plugin, Action (P, A, I) | `uv run pytest -q tests/probe` | Start the client cleanly and run a lookup against a local matrix. Use mock servers for protocol and redaction tests. |
| Adapters, fixtures (C) | `uv run canitoolcall validate` and `uv run pytest -q tests/adapters tests/core/test_fixture_generators.py` | Build the engine env and replay offline. Count executed engine tests separately from skips. List changed fixture IDs with their causes. |
| Release, snapshots (R) | `uv run pytest -q tests/core/test_results_snapshot.py` and `uv run python scripts/check_release.py` | Follow [publishing](docs/PUBLISHING.md). |
| Live pilots (T) | See the [probe reference](docs/probe.md) | Get the operator's approval for the target and the real requests. Record runtime, model, API and date. Review the evidence before you share it. |

## Add a model family: one PR

Suppose the new family's slug is `acme`, for a model `acme-ai/Acme-3`. The PR contains these files:

| File | What it holds |
|---|---|
| `docs/formats/acme.md` | the format notes: the exact raw text, the special tokens, the source template URL and revision, the engine parsers that handle the format (with both vLLM's and SGLang's names), and known bugs with issue URLs |
| `fixtures/acme/family.json` | the family metadata |
| `fixtures/acme/*.jsonl` | the fixtures, grouped by topic (`basic.jsonl`, `parallel.jsonl`, `edge.jsonl`, `truncated.jsonl`, …) |
| `scripts/fixtures/acme/build.py` | the generator that reproduces every `template_render` fixture |
| `src/canitoolcall/adapters/<engine>.py` | only if an adapter needs a parser mapping for `acme` |

### Step by step

1. **Write the format notes first.** Render an assistant tool-call message through the model's **official** chat template or encoder, for example with `apply_chat_template` or the vendor's encoder library. Paste the output verbatim into `docs/formats/acme.md` and record the template URL at a pinned revision. Look up which parser each engine uses for it. [`docs/formats/qwen3-hermes.md`](docs/formats/qwen3-hermes.md) is a good model.

2. **Write `fixtures/acme/family.json`** (schema: [`spec/family.schema.json`](spec/family.schema.json)):
   - `slug`, `name`, `spec_version` and `has_reasoning`
   - `markers`: every special string that must never leak into content, reasoning or arguments. The `no_leakage` check uses this list.
   - `reference_models`: the models whose tokenizer and template the adapters use, each with:
     - `repo` and `revision` (a full commit sha)
     - `stop_tokens`, from `generation_config.json`
     - `default_generation_prompt`, when `add_generation_prompt` pre-fills text such as `<think>\n`
   - `format_notes`: `docs/formats/acme.md`

3. **Write the generator, `scripts/fixtures/acme/build.py`.** Follow the "Token ids come first" rule in the spec:
   1. Render with `apply_chat_template(tokenize=True)`.
   2. Slice off the prompt ids.
   3. Cut at the first stop id.
   4. Store the result as `output_token_ids`, with a `tokenizer` pin.
   5. Set `raw_output` to those ids decoded with `skip_special_tokens=False`.

   Download only config and tokenizer files at pinned revisions, never weights. The script must be deterministic: re-running it must leave `git diff` clean. [`scripts/fixtures/qwen3-hermes/build.py`](scripts/fixtures/qwen3-hermes/build.py) is a complete example.

4. **Cover the edge cases.** Aim for about 20 fixtures and use the tags from the spec:
   - `single-call`, `parallel-calls` and `no-call`
   - `nested-json`, `unicode`, `string-escapes` and `numeric-arguments`
   - `empty-arguments` and `marker-in-arguments`
   - `text-before-call`, `text-after-call`, `reasoning` and `reasoning-prefilled`
   - `multi-turn` and `long-arguments`
   - `truncated` and `malformed`: these carry an `expected_error` instead of `expected`
   - `regression`: for fixtures taken from bug reports

5. **Validate:** `uv run canitoolcall validate fixtures/acme/`.

6. **Replay it** through every engine you can build, for example `uv run canitoolcall run --engine vllm --family acme --out results/acme`, and look at the result with `uv run canitoolcall matrix --results results/acme`. If the engine has no parser for the family, the adapter's `supports()` must say so with a reason and a [reason code](spec/README.md#unsupported-reason-codes), and the result is `unsupported`. When a failure looks like a real engine bug, first check that the fixture is right, then say so in the PR.

7. **Open the PR** with the checklist below.

### PR checklist

- [ ] Every fixture has `provenance` (see below). Every `template_render` fixture names its `generator` and records `template_sha256`.
- [ ] `output_token_ids` and `tokenizer` are present wherever the source allows.
- [ ] Re-running the generator leaves `git diff` clean.
- [ ] `canitoolcall validate` reports 0 issues, and the full lint and test command passes.
- [ ] `uv run python scripts/coverage_facts.py` has updated the corpus totals in `docs/coverage-facts.json` and reports nothing left to fix by hand (for example the fixture total in the README diagram and the family list).
- [ ] `docs/formats/acme.md` cites the template and every engine parser by URL at a pinned revision.

## Fixture provenance rules

**Never type a format by hand, and never invent one.** A fixture that looks plausible but is wrong makes an engine look broken when it is not. Every fixture needs a `provenance` block, in this order of preference:

| `kind` | When | `source_url` | `license` |
|---|---|---|---|
| `template_render` | rendered through the official chat template or encoder by your generator script | the template file at the pinned revision | the model repo's license |
| `engine_test` | copied verbatim from an engine's test suite | the test file at a commit, with a line anchor | vLLM, SGLang and transformers: Apache-2.0; llama.cpp and Ollama: MIT. Add `attribution`. |
| `bug_report` | reproduces a public issue | the issue or comment URL | `NOASSERTION`, plus a short quote |
| `recorded` | a real generation captured from the model | the log or dataset | as stated |
| `spec_example` | quoted verbatim from the format's official spec or reference-library docs | the document at a commit, with a line anchor | the spec's license |

**Rendering a past turn is not the same as generating one.** Chat templates serialize *history*, and history can differ from what the model *generates*:

- Mistral v11 templates add a `[CALL_ID]` when the call has an id. Whether the model generates one is unverified.
- gpt-oss history puts the recipient in the role header.

Engines parse generations. When the two differ, use an `engine_test` or `recorded` source, and explain why in `notes`.

**Ids never change.** A fixture id is `acme/<kebab-name>` and is stable forever. If a fixture's content changes meaningfully, add a new id and delete the old one.

## Add an engine adapter

An adapter counts only if it runs **the engine's own parser code at a pinned version**. Never reimplement a parser. If something cannot run, report it as `unsupported`.

1. **Build the environment.** `scripts/engines/<engine>.sh` builds `.venvs/<engine>` with pinned versions, plus any checkout or harness under `.engines/<engine>/` (gitignored). It must work on Linux and macOS, on x86_64 and arm64, with no GPU and no model weights.
2. **Write the adapter class.** `src/canitoolcall/adapters/<engine>.py` defines one subclass of `canitoolcall.adapters.base.Adapter`, whose docstrings say what each method returns.
   - Follow the ten rules of the [adapter contract](docs/DESIGN.md#adapter-contract). They cover detokenization, serving entry points, stop tokens, exceptions and pinning, and each one exists because an adapter broke without it.
   - Import only the **standard library** at module level. Import the engine inside methods, because the worker loads the module inside the engine's venv with only `src/` on the path.
   - Implement `special_token_ids` if you can. It enables the `special` strategy.
   - Set `tokens_per_step = "one"` if the engine's server streams one event per generated token. Multi-token chunkings are then reported as synthetic and not counted.
3. **Compiled engines.** For an engine like llama.cpp or Ollama, put the harness in `harnesses/<engine>/`. It speaks JSON lines, and one process serves a whole run.
4. **Register it.** Add one line to the `ENGINES` registry in `src/canitoolcall/adapters/__init__.py`, and add the engine to the matrix in `.github/workflows/nightly.yml`.
5. **Record when the version came out.** Add the pin to `src/canitoolcall/pins.py`. For Ollama, also run `scripts/engines/ollama_routes.py`, which records the route each library model takes at the pin. When you move a pin, also check every entry for that engine in [`disputed.json`](spec/README.md#disputed-results-15): add the new version if the reason still holds, or remove the entry. Tests fail until both are done. Then read the [finding pages](spec/README.md#findings-16) of a local site build. Their "Fails in" and "Passes in" lists follow the results, but the causes in `findings.json` were written by hand for the version they name.
6. **Test it.** Put the tests in `tests/adapters/test_<engine>.py`:
   - a fast test of `supports` and `parser_config` that needs no engine
   - `@pytest.mark.engine("<engine>")` tests that replay at least one fixture per supported family through the real worker

   Run them offline with `HF_HUB_OFFLINE=1 uv run pytest -q --engine <engine>`. The nightly runs the same tests, and a failed or skipped one stops publication.

### When a change alters published results

If you change an adapter, a check or a fixture and an engine's results change at the same pin, the nightly refuses to publish them until they are acknowledged. Add the acknowledgement in the same PR: [Unexplained status changes](docs/PUBLISHING.md#unexplained-status-changes) shows how to print the entries and where they go. A new engine pin needs them only for passing fixtures that became `unsupported`.

## Reporting a parser bug upstream

Each failing cell on the matrix site has a page with:

- the failing checks and strategies
- the observed parse, as a diff against the expected one
- the parser configuration
- a one-line replay command

Before you file an issue with an engine:

1. Check [what was already reported](docs/upstream-reports.md), and search the engine's own tracker.
2. Re-run the replay command against the pinned version, and check whether the engine's latest release still has the bug.
3. Check the fixture's provenance, and the [known fidelity limits](docs/DESIGN.md#known-fidelity-limits) for that engine.
4. Follow the project's policy on AI-assisted reports ([AGENTS.md](AGENTS.md#rules-please-follow-them-they-protect-the-projects-credibility), rule 3).
5. Link the fixture record in the issue.

## Style

Keep code typed (`mypy --strict`), use dataclasses, and format with `ruff format` (line length 120). Keep dependencies of the main package minimal. Write tests with pytest; the site's tests build their inputs with `RunResults` rather than committing results files.
