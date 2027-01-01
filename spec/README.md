# CanIToolCall fixture spec v0.2

A **fixture** is one raw model output together with the tools offered and the parse a correct engine must produce. Fixtures are language-neutral JSON Lines files, so any harness (Python, Rust, TypeScript, Go) can replay them.

| File | What it defines |
|---|---|
| [`fixture.schema.json`](fixture.schema.json) | One fixture record (one JSONL line) |
| [`family.schema.json`](family.schema.json) | `fixtures/<slug>/family.json`, the metadata shared by a family |
| [`results.schema.json`](results.schema.json) | The results file written by `canitoolcall run` |
| [`matrix.schema.json`](matrix.schema.json) | The aggregated `matrix.json` published with the site |

Validate everything with:

```sh
uv run canitoolcall validate            # all of fixtures/
uv run canitoolcall validate fixtures/qwen3-hermes/
```

## Layout

```
fixtures/
  <family-slug>/
    family.json           # family metadata (markers, reference models, notes link)
    <topic>.jsonl         # one fixture per line, e.g. basic.jsonl, parallel.jsonl, edge.jsonl
```

The family slug is the directory name, the `family` field, and the prefix of every `id` (`qwen3-hermes/parallel-two-calls-thinking`). Ids are stable forever. If content changes meaningfully, add a new id and delete the old one; never repurpose an id.

## Fixture fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | `<family>/<kebab-name>`, globally unique |
| `family` | yes | family slug |
| `models` | yes | HF repo ids that emit exactly this format. `models[0]` is the reference model for tokenizer and template |
| `spec_version` | yes | `"0.2"` (readers accept any `0.x`) |
| `provenance` | yes | `{kind, source_url, revision, license, generator?, template_sha256?, attribution?}` (see below) |
| `tools` | yes | the tools offered, in OpenAI function format |
| `raw_output` | yes | the **exact** completion: after the generation prompt, before the stop token, with special tokens written literally |
| `expected` | one of | `{content, reasoning_content, tool_calls: [{name, arguments}]}` |
| `expected_error` | one of | `{reason, accept: [no_tool_calls \| content_passthrough \| exception]}` for truncated or malformed output |
| `tags` | yes | edge-case tags (enum in the schema, or custom `x-*`) |
| `output_token_ids` | recommended | token ids of `raw_output` under `tokenizer` |
| `tokenizer` | with ids | `{repo, revision, mode: hf\|mistral}`. `repo`@`revision` must be `models[0]` at its pinned revision in `family.json`, or that reference model's declared `mirror` (for gated repos). Revisions are full 40-hex commit shas, never branch names: adapters load tokenizers from this pin, and only a short reviewed allowlist of pins may run repository code (`trust_remote_code`) |
| `generation_prompt` | optional | the text `add_generation_prompt` appends, when it matters (e.g. it pre-fills `<think>\n`) |
| `thinking` | optional | whether thinking was enabled in the request; `null` means the template default |
| `assumes` | optional | unique replay requirements; currently only `stop_token_ignored` |
| `finish` | optional | `{reason: stop\|length, token: string\|null}`; actual termination, not candidate stops |
| `notes` | optional | free text |

### Provenance is mandatory. Never invent formats.

| `kind` | Use when | `source_url` points to | Typical license |
|---|---|---|---|
| `template_render` | You rendered an assistant tool-call message through the model's **official** chat template or encoder (HF Jinja, `openai-harmony`, `mistral_common`, DeepSeek/Moonshot encoder scripts) | the template file at the pinned revision | the model repo's license |
| `engine_test` | You copied a raw output from an engine's test suite | the test file at a commit, with line anchor | vLLM/SGLang/transformers Apache-2.0, llama.cpp/Ollama MIT |
| `bug_report` | The output reproduces a public issue | the issue or PR (comment) URL | `NOASSERTION` plus a short quote |
| `recorded` | A real generation captured from the model | the recording log or dataset | as stated |
| `spec_example` | An example quoted verbatim from the format's official specification (e.g. openai/harmony `docs/format.md`) | the spec document at a commit, with line anchor | the spec's license |

`template_render` fixtures must name the `generator` script in `scripts/fixtures/` that reproduces them, and should record `template_sha256`.

**History rendering is not generation.** A chat template serializes a *past* assistant turn. That can differ from what the model generates, and engines parse *generations*. Known cases (see `docs/formats/`):
- Mistral v11 history renders add `[CALL_ID]<id>` when the call has an id. mistral-common's generation grammar has no `[CALL_ID]`, but that grammar only constrains guided decoding, and llama.cpp's own Mistral-Small-3.2 tests assume the model emits it. Which form the model generates freely is **unverified**, so both shapes are covered (engine tests for `[CALL_ID]`, id-less renders otherwise; see `docs/formats/mistral.md`).
- gpt-oss templates put the recipient in the role header (`<|start|>assistant to=functions.X<|channel|>commentary`), while generations put it after the channel. The Harmony spec allows both (`docs/format.md`: "The recipient might be defined in the role or channel section of the header"). Role-header fixtures are tagged `x-recipient-in-role`, channel-form ones `x-recipient-in-channel`, so the matrix and triage can count one gap once rather than once per fixture.
- The generation stop token is cut: `<|call|>` for Harmony, `<|im_end|>` for Qwen, `<tool_call|>`/`<|tool_response>` for Gemma 4.

When the two differ, prefer `engine_test` or `recorded` sources, and say so in `notes`.

**Derived fixtures are tagged.** A fixture whose `raw_output` is not quoted verbatim from its `source_url` (for example a `bug_report` fixture built by applying the reported malformation to a template render, or a token-prefix truncation of a `spec_example`) carries `x-derived` or `x-derived-truncation`, and its `notes` say how it was made.

### Replay conditions and generation termination

`assumes` is input applicability, not an expected parse. `stop_token_ignored`
marks output that only reaches a parser when normal stop-token handling is
bypassed, such as the two imported gpt-oss sequences continuing after `<|call|>`.
No current adapter implements that requirement: these two cases are reported
as `unsupported` with a reason and no checks, not as parser failures or passes.
Unknown assumption names and contradictory metadata are validation errors.

An optional `finish` records **the actual ending**:

- `{"reason": "length", "token": null}` means the output was cut; append no stop.
- `{"reason": "stop", "token": "<literal token>"}` identifies the actual token,
  which can be a non-first entry of the reference model's `stop_tokens`.
- A length finish with a token, a stop finish with the legacy `truncated` tag,
  or an output already ending in its declared terminal token is invalid.
- Stop-without-token semantics remain deferred. Do not invent a token or turn
  an unknown ending into a length finish.

When `finish` is absent, **all legacy adapter behavior is retained**, including
existing family-specific stop selection and the `truncated` tag. No corpus-wide
migration is required. Absent fields stay absent through serialization; an
explicit empty `assumes` list stays present. `ReplayInput.stop_tokens` remains
the full set of candidate stops, separate from `ReplayInput.finish`.

The nonabstract `Adapter.supports_replay(raw)` sees only replay input, never
`expected` or `expected_error`. Its default preserves the original family/model
`Support` and reason for unmarked legacy inputs, and declines unimplemented
conditions. An override may narrow that support, never widen it; the worker
retains the family refusal guard and checks applicability before `units`, either
parse path, or `parser_config`. Putting `unsupported` in a scored `CheckResult`
is an error, not a way to manufacture a passing case.

SGLang and llama.cpp consume explicit finish metadata in their existing shared
stop-plan/request paths. The other adapters conservatively decline explicit
finishes until their serving-path handling is implemented and tested. No
adapter opts into `stop_token_ignored`. Parser configuration retains the explicit
`replay_conditions` plus any engine-specific stop observation. Legacy parser
configuration is unchanged when both optional fields are absent.

### Token ids come first

Re-encoding text is lossy for some tokenizers (`mistral_common` never maps the text `[TOOL_CALLS]` to its control token). Generators therefore render with `apply_chat_template(tokenize=True)`, slice off the prompt ids, cut at the first stop id from `generation_config.json`, and store the ids in `output_token_ids` together with the `tokenizer` pin. `raw_output` is then the ids decoded with `skip_special_tokens=False`. Adapters must use `output_token_ids` when present and only fall back to tokenizing `raw_output` otherwise.

## Expected results

- `content` and `reasoning_content` are strings or `null`. `null` means absent; `""` is treated as `null`.
- **Content around tool calls** is ordinary content: the text before and after a call (or a tool-calls section) is concatenated verbatim, in order, with nothing inserted or removed between the segments. Fixtures whose expected value depends on this rule rather than on the format itself are tagged `x-policy`.
- `tool_calls` are listed in emission order. `arguments` is a JSON **object** and is compared after parsing, so key order and whitespace do not matter, but value types do (`3` ≠ `"3"`).
- Use `expected_error` for outputs that are truncated or malformed. The parser passes if it does one of the `accept` outcomes:
  - `no_tool_calls`: no exception, no calls
  - `content_passthrough`: no calls, and the text comes back as content
  - `exception`: the engine's parser raised

  Fixtures made by cutting a template render short (a token prefix, which is what `max_tokens` produces) accept all three outcomes. They carry the `truncated` tag, which means the generation ended at `max_tokens`: the model never emitted a stop token, so adapters must replay the finish as `finish_reason: "length"` and never append a stop token. A fixture copied from an engine test or a bug report may accept fewer when its source says which outcome is correct, and its `notes` say why.

  Returning a tool call for output that was cut off is deliberately **not** an accepted outcome (there is no `partial_call`). The model never finished that call. Its arguments are either invalid JSON, which crashes clients that parse them, or they were silently completed by the parser, and the client would then run a call the model never made. This includes a (partial) call that a streaming parse returned before it raised: the client had already received it. Some OpenAI-compatible servers return such a call together with `finish_reason: "length"`. A client that checks `finish_reason` can cope with that, but because it is unsafe by default, these fixtures judge it `fail`. The matrix shows these results under the `expected_error` check, so they can be told apart from mis-parses of complete output. When two parallel calls are cut in the second one, fixtures expect the first, complete call to be kept.

  How malformed (complete but broken) output must be handled, how streaming and non-streaming results may differ on it, and how raised exceptions count are in the accepted [recovery contract](../docs/formats/recovery.md) ([#36](https://github.com/redd34/canitoolcall/issues/36)).

## Checks

For each fixture and engine, the runner produces one non-streaming parse and one streaming parse per chunking strategy. Then it applies these checks:

| Check | Passes when |
|---|---|
| `expected_match` | the result equals `expected` (per strategy, including `nonstream`) |
| `expected_error` | the outcome is in `expected_error.accept` |
| `stream_equals_nonstream` | every streaming result equals the non-streaming result (for `expected_error` fixtures, a recovered-text-only difference is `soft_pass`) |
| `split_invariance` | all streaming results are equal to one another (with the same `expected_error` exception as the row above) |
| `no_leakage` | no family marker appears in content, reasoning or argument strings unless `expected` contains it verbatim (for `expected_error` fixtures, see below) |
| `arguments_json` | every `arguments_raw` parses as a JSON object |
| `arguments_schema` | every call's arguments validate against the tool's `parameters` schema, and the name is one of the offered tools |
| `parallel_order` | the number of calls and their order of names match `expected` |

A case's status is the worst over its checks: `fail` > `error` > `soft_pass` > `pass`. It is `unsupported` when the adapter has no parser configuration for the family or model, and the case then records the adapter's `reason` and `reason_code` (see below). `error` is reserved for **harness** problems; an exception raised by the engine's own parser is a parse outcome and is judged by the checks.

Check details (policy of `canitoolcall.checks`):

- **Rows.** Each check emits one row per parse it applies to (`nonstream` or a strategy id). `split_invariance` emits a single row with strategy `*`, comparing every realistic stream with the `one` stream. `arguments_json` and `arguments_schema` emit rows only for parses that returned tool calls. `parallel_order` applies only when `expected` has two or more calls.
- **Arguments** are compared as parsed JSON: key order and whitespace don't matter, and value types do (`3` ≠ `"3"`, `true` ≠ `1`). `1` and `1.0` are the same JSON number. Text that is not strict JSON never equals a valid parse. That includes `""` for a no-argument call, a double-encoded string, `NaN`/`Infinity`, an object with a duplicate key (clients may keep either value), and a missing (`null`) `arguments_raw`.
- **Exceptions.** Two parses that raised are equal when the exception *type* matches; messages may differ.
- **Cross-mode comparison of `expected_error` fixtures.** Text recovered from malformed or truncated output has no reference value. So when `stream_equals_nonstream` or `split_invariance` compares two parses of an `expected_error` fixture that return the same tool calls and the same exception type, and differ only in `content` or `reasoning_content`, the row is `soft_pass` with a detail starting `recovered text only`. A differing call or a differing raise is still `fail`, and `expected` fixtures are unaffected. See the [recovery contract](../docs/formats/recovery.md), section 3.
- **`expected_error`.** A result is `content_passthrough` when its content equals `raw_output`. Equality after stripping surrounding whitespace also counts, but that alone gives `soft_pass`.
- **`no_leakage`** also scans tool names and JSON object keys. For an `expected_error` fixture, markers in `content` are allowed only when `accept` lists `content_passthrough`. A fixture that leaves it out says that markup must not reach the client.
- **`arguments_schema`.** A call whose arguments equal the expected arguments passes even if they violate the schema: the model emitted them, and the engine returned them faithfully. An invalid tool schema is a fixture problem and gives `error`.
- **Synthetic streams** get rows like any other stream, but those rows never count toward the case status, and `split_invariance` leaves them out. `char:<seed>` is always synthetic. Multi-token strategies (`one`, `special`, `rand:<seed>:<max>` with `max` > 1) are synthetic for engines whose server emits one event per generated token (llama-server, Ollama, transformers `serve`, `mlx_lm.server`; the adapter's `tokens_per_step = "one"`), because those servers normally send one token per event. The results file lists them in `run.synthetic_strategies`.
- **Skipped strategies.** When the worker cannot run a requested strategy for a case, the case lists it in `skipped_strategies` with the reason. Examples: `special` when the adapter doesn't expose special token ids, and `char:*` when the adapter has no text-delta path.

### Unsupported reason codes

An `unsupported` case keeps the adapter's free-text `reason` verbatim and adds a `reason_code`, which the adapter states in `Support(False, reason, code)`:

| Code | Meaning | Example (2026-12-17 snapshot) |
|---|---|---|
| `missing_parser` | The engine at the pin has no parser for this format or model. | mlx-lm 0.32.2 has no tool parser for the deepseek format. |
| `unmapped_route` | The engine serves it, but this suite's adapter does not map or replay that route yet. | Ollama serves Qwen3-4B-Instruct-2507 through llama-server's own chat parser, which the adapter does not replay. |
| `unavailable_assets` | An asset the replay needs, such as a chat template or a vocab GGUF, is unavailable. | llama.cpp has no authoritative Llama 4 chat template to derive its parser from. |
| `unsupported_assumption` | The adapter does not implement the fixture's replay conditions (`assumes`, `finish`). | `stop_token_ignored` on the two gpt-oss sequences that continue after `<|call|>`. |
| `unknown` | No code is known. | An adapter that states no code. |

Reports written before codes existed have no `reason_code`. Readers classify only the exact messages adapters wrote then (`canitoolcall.results.legacy_reason_code`) and treat everything else, and any code they do not recognize, as `unknown`. They never guess from similar text.

## Chunking strategies

Streams are built from groups of **token ids**, never from characters, because engines never split a token and special tokens are atomic. Each engine detokenizes the groups with its own incremental detokenizer.

| id | Meaning |
|---|---|
| `one` | the whole output in one delta |
| `special` | split at special-token boundaries: every special token is its own delta, and each run of ordinary tokens between them is one delta. The adapter supplies the engine tokenizer's special ids |
| `token` | one token per delta |
| `rand:<seed>:<max>` | seeded random groups of 1..`max` tokens (Python `random.Random(seed)`) |
| `char:<seed>` | synthetic per-character stress (can split special tokens). Opt-in only and reported separately, because it is not realistic |

Which strategies count depends on the engine: see "Synthetic streams" above.

The default set is `one`, `special`, `token`, and `rand:1:8` … `rand:5:8`. The same seed always gives the same grouping, on every machine.

## Normalization policy `soft-v1`

Engines disagree on whitespace in ways users rarely notice. Results distinguish:
- **strict** equality: `""` becomes `null`; everything else is compared exactly (arguments as parsed JSON).
- **soft** equality (`soft-v1`): `content` and `reasoning_content` are stripped of leading and trailing whitespace, and a whitespace-only string becomes `null`.

Strict equality gives `pass`. Soft-only equality gives `soft_pass`, which the matrix shows separately. Everything else is `fail`, except a recovered-text-only difference between modes on an `expected_error` fixture, which is also `soft_pass` (see "Cross-mode comparison" under Checks).

## Versioning

`spec_version` follows `MAJOR.MINOR`. Adding optional fields or tags is a minor bump. Changing required fields or semantics is a major bump. Harnesses must reject fixtures with an unknown major version.

| Version | Change |
|---|---|
| 0.2 | Optional `assumes` and `finish` fields ([#9](https://github.com/redd34/canitoolcall/issues/9)). A 0.1 fixture is a valid 0.2 fixture. |
| 0.1 | First published version. |

## Results files and run identity

`canitoolcall run` writes one results file per run ([`results.schema.json`](results.schema.json)) to `<out>/<engine>-<version>.json`. If that file (or its `.json.gz`) already holds an earlier run, the new run goes to `<engine>-<version>-<first 12 characters of run_id>.json`, so both are kept.

`canitoolcall matrix` shows one run per engine@version: the latest one that covers every fixture and strategy of the others. A newer run that covers less, such as a one-fixture replay, is ignored, and the command names its file. The command refuses a directory in which no run covers the others (say, one run per family), in which a `release` and a `development` run share an engine@version, or in which `X.json` and `X.json.gz` both exist.

Results `schema_version` 0.2 adds optional identity fields to `run`. A 0.1 report is a valid 0.2 report. Readers treat a missing or `null` field as unknown and never fill it in.

| Field | Meaning and source |
|---|---|
| `run_id` | Random 32-hex id of this replay, so runs that share an engine version stay distinct |
| `track` | `release` when the engine reports its adapter's pinned version (the release columns), `development` when the version is a PEP 440 `.dev` build or `canitoolcall run --track development` says so (the upstream-PR verifiers do), otherwise `null` |
| `suite_commit`, `suite_dirty` | `git rev-parse HEAD` of the canitoolcall checkout that ran, and whether tracked files had uncommitted changes. Both `null` for an installed package (use `canitoolcall_version`) or without git |
| `dependencies_digest` | sha256 over the sorted, newline-joined `name==version` (names normalized) of every distribution the engine interpreter can import, except canitoolcall. The worker computes it with the standard library |
| `families_digest` | sha256 over the selected family slugs and their canonical `family.json` (`null` for a missing one) |
| `selection` | The `families`, `tags` and `ids` filters; an empty list means no filter. Fixture paths are not recorded. The selected IDs are the cases' `fixture_id` values |
| `checks` | The check registry in reporting order. With `normalization`, it is the check policy |

Fields from 0.1 complete the identity: `canitoolcall_version`, `engine` (`version`, `commit`, `details` with key dependency pins), `run.platform` (OS and architecture), `run.python` (the engine interpreter), `run.fixtures_digest`, `run.strategies` and `run.synthetic_strategies`. No username, hostname, path or environment variable value is recorded.

Two runs are comparable fixture by fixture when they agree on `fixtures_digest`, `families_digest`, `strategies`, `synthetic_strategies`, `normalization` and `checks`, and come from the same suite (`suite_commit` with `suite_dirty` false, or else `canitoolcall_version`). Engine versions, `track`, `platform`, `python` and `dependencies_digest` say what differs between the two engines. If a field is unknown on either side, the comparison is unverified.

## `matrix.json`

`canitoolcall matrix` writes `matrix.json` next to the site (published at <https://redd34.github.io/canitoolcall/matrix.json>). `canitoolcall lookup` reads it, and other tools may too. Its schema is [`matrix.schema.json`](matrix.schema.json).

| Field | Meaning |
|---|---|
| `schema_version` | `MAJOR.MINOR` string, currently `"1.6"` |
| `canitoolcall_version` | version of the tool that built it |
| `generated_at` | ISO 8601 UTC time of the build (since 1.4) |
| `families` | family slugs |
| `family_info` | optional `{slug: {name, models}}` (display name, HF repo ids from `family.json` and the fixtures); present when the corpus was available at build time |
| `aliases` | since 1.6, optional: untested repos with the same template and tokenizer as a tested model ([below](#aliases-16)) |
| `findings` | since 1.6, optional: known bugs with a page on the site ([below](#findings-16)) |
| `engines` | one entry per column: `name`, `version`, `commit`, `run_started_at`, `run_finished_at`, and since 1.4 `data`, the site-relative path of the published results file. Since 1.5 `version_date` (`{kind, date}`) says when that engine version came out: its first PyPI upload (`release`) or commit date (`commit`), in UTC. It is absent when we have not recorded it |
| `freshness` | since 1.4: per engine, how old its evidence is and what the latest nightly attempt did (see below) |
| `cells` | one per family and engine: `status` (worst over supported cases, see [disputed results](#disputed-results-15) for the exception), `counts` per status, `pass_rate` (strict pass over supported cases, `null` if none), `stress_failures`, per-check `checks`, `unsupported_reasons` (since 1.4, below), `run_at` (ISO 8601 time the run finished; pick an engine's newest version by this, not by the version string, which may be a commit hash), `page` (site-relative cell page), and optional `models`: `{repo: {status, counts, pass_rate, unsupported_reasons?, failing_fixtures?, findings?, evidence?, page?}}` over the cases whose fixture lists that repo in its `models` (a fixture listing several models counts for each; published only for a verified selection with complete model metadata) |

Versioning rule: adding optional fields is a minor bump; removing or renaming a field, or changing its meaning, is a major bump. Readers must ignore unknown fields and must reject an unknown major version.

### Model evidence (1.1)

A model row still aggregates every fixture listing that repo. Its optional `evidence` object explains which reference model supplied the parser configuration. The first repo in each fixture's `models` array is its reference.

| Field | Meaning |
|---|---|
| `reference_models` | Sorted, distinct reference repo IDs across all cases in the row, including unsupported cases and harness errors. |
| `direct` | Counts by status for fixtures where this repo is the reference. |
| `shared` | Counts by status for fixtures where another repo is the reference and this repo shares the output format. |
| `basis` | `direct` or `shared` if only that group has scored cases, `mixed` if both do, and `unscored` if neither does. |

Each group reports `pass`, `soft_pass`, `fail`, `error` and `unsupported`, including zeros. Adding the groups status by status gives the existing `counts`. Only the first three statuses count as scored evidence. The aggregate `pass_rate` retains its original denominator, which includes harness errors and excludes unsupported cases.

For example, a row can have `status: pass` and `basis: shared` even if no scored fixture used that repo as its reference. Direct evidence describes offline parser replay. It says nothing about how often a running model emits that format.

Treat an absent `evidence` field (including 1.0 data) as unknown. If any case in a cell lacks fixture model metadata, the builder omits the entire `models` breakdown for that cell.

### Historical attribution (1.2)

Each cell's optional `fixtures_digest_matches` flag reports whether the builder verified the run's selected fixtures against its recorded `fixtures_digest`. The digest covers all cases in that engine run across families, including unsupported cases. Extra fixtures outside the selection have no effect.

If a selected fixture is missing or changed, even under the same ID, every cell from that run has `fixtures_digest_matches: false` and omits `models`. Family counts remain available. The build-time `family_info` still resolves model names for lookup, which falls back to family scope. To recover per-model rows, rebuild with the original fixtures. An absent flag in an older matrix means the digest check is unknown.

### Model pages (1.3)

A verified model row can supply its own `page`. Resolve this path relative to the directory containing `matrix.json`. Use the supplied value because the generated filename includes a hash of the exact repository ID. The page identifies the engine version, family, model and run date. It links each matching fixture to the family page, whose existing `cells[].page` stays valid.

The scenario table groups fixtures by expected calls and reasoning, with separate recovery rows. Each mode counts a fixture once if it has an applicable check in that mode. A strict pass requires every applicable check in the group to pass. Cross-mode checks cover stream equivalence and split invariance. Synthetic stress appears separately. Skipped strategies contribute no checks. The mode columns overlap, so use the row's `counts` for totals.

`lookup --json` and the MCP `lookup` tool select the newest run per engine. Read each returned cell as follows.

| Field | Interpretation |
|---|---|
| `scope` | `model` means the counts belong to that repository. A `family` fallback gives no verdict on the requested model. |
| `evidence` | The model's evidence object, or `null` for family results and older rows without an evidence breakdown. |
| `unsupported_reasons` | Why the scope's unsupported cases were not replayed (see "Unsupported reasons (1.4)"). |
| `disputed` | What was left out of the scope's `status`, `counts` and `evidence`, and why (see "Disputed results (1.5)"). `null` when nothing is disputed, and for matrices older than 1.5. |
| `failing_fixtures` | IDs of the model's failing fixtures (see "Failing fixtures (1.6)"). `null` when unknown: a family row, or a matrix older than 1.6. |
| `findings` | Known bugs that some of this row's failures show, as `[{id, title, url}]` (see "Findings (1.6)"). `null` when unknown: a run with unverified fixtures, or a matrix older than 1.6. |
| `version_date` | When the engine version came out, as `{kind, date}`, or `null` when unknown. |
| `fixtures_digest_matches` | `true` for a verified run, `false` for a mismatch and `null` when unknown. |
| `page_scope`, `url` | The destination is a model page when available. Older model rows may still link to a family page. |
| `report_url` | A GitHub new-issue link for the [result mismatch form](../.github/ISSUE_TEMPLATE/result_mismatch.yml), prefilled with this row's family, model (if named), engine, version and commit, run date, status and scope. The page link is included only when it is on the published site, never for a local or other matrix location. Opening it sends nothing; the person reviews the draft and submits it, or not. |

At the top level, `model` is the tested repository ID a model name resolved to, or `null` for a family query, and `matched_by` says how: `family slug`, `family name`, `model name`, `same template` (an [alias](#aliases-16)) or `partial match` (part of one family's slug or name). A name without its organisation, in another case or as a huggingface.co URL resolves to a model only when it matches one repository. Version numbers are compared whole, so `qwen3.8` is not `Qwen3-8B`. A hyphen or underscore can stand for the version dot when that fits one repository: `glm-4-5` is `GLM-4.5`.

`note` is a sentence about what the rows do not cover. It is present for a partial match, for an alias, and when a named model only has family rows. Show it with the result. When the engine was given as an alias such as `llama.cpp`, `mlx-lm` or `hf`, `engine_alias` is `{query, engine}`; it is absent otherwise. Part of a model name, ambiguous names, Ollama tags, unlisted quantized builds and unknown models are errors, not answers. The message lists candidate repository IDs, or else "tested relatives" that share the leading name and version (or size, for a name without a version, such as gpt-oss). Neither is a result for the name that was asked for.

For a local matrix, both clients resolve links as `file:` URLs. Keep the generated site alongside the JSON file if you want to open these links locally. A remote matrix uses the source URL's directory without user credentials, query or fragment.

### Unsupported reasons (1.4)

Cells and model rows list `unsupported_reasons`: `[{code, reason, count}]`, one entry per distinct code and recorded reason, most frequent first. The counts add up to `counts.unsupported`, and the list is empty when nothing was unsupported. `reason` is exactly what the results file recorded. Codes are those of [unsupported reason codes](#unsupported-reason-codes); results files without codes are classified as described there.

In `lookup --json` and the MCP `lookup` tool, each cell has `unsupported_reasons` for its scope. A code this version does not know becomes `unknown`. An older matrix without the field gives one `{"code": "unknown", "reason": null, "count": N}` entry when it has N unsupported cases.

### Freshness and attempts (1.4)

`freshness.engines` has one entry per engine name, covering every engine with a column and every engine the latest attempt included. Agents cite the run date, so read these fields before citing a result.

| Field | Meaning |
|---|---|
| `last_tested_at` | The newest `run_finished_at` of the engine's columns. Only results files set it, so a failed attempt never refreshes it. `null` when the matrix has no evidence for the engine. |
| `last_attempted_at` | When the latest nightly attempt was recorded (after all engine jobs ended). `null` when unknown, for example in a local build. |
| `last_attempt` | `published` (this attempt's report is the evidence), `withheld` (the report validated, but another engine failed or a status changed without an explanation, so the night published nothing new), `failed` (setup, replay or report validation failed) or `unavailable` (the engine's setup reported that it cannot run on the nightly's platform, so it was skipped; today only `mlx_lm.sh` reports this, with exit 3). `null` when unknown. |
| `status` | At `generated_at`: `unavailable` without evidence, `stale` when `last_tested_at` is more than `stale_after_hours` older, else `fresh`. |

`stale_after_hours` is 72. A healthy nightly keeps evidence under about 30 hours old (03:17 UTC start, up to two hours of replay, and scheduled runs that GitHub may start late). One failed night takes it to about 54 hours, so 72 hours lets one bad night pass, since the failed attempt is reported separately, and marks the engine stale after a second night without new evidence. A static page cannot update its own status, so recompute it against your clock: `lookup` (CLI and MCP) does, and returns each row's `freshness` with `freshness_checked_at`, `stale_after_hours`, `generated_at` and `unavailable_engines`. A row's `status` and `last_tested_at` come from that row's own `run_at`, since a newer version of the engine may not have replayed the family. For a matrix older than 1.4, lookup derives `last_tested_at` from the runs and leaves the attempt fields `null`.

`canitoolcall matrix --attempts FILE` supplies the attempt. `scripts/validate_nightly.py --attempt-out FILE` writes it: `{"attempted_at", "url"?, "engines": {name: outcome}}`. The build refuses a record that says an engine was `published` without a run for it, or that is older than an engine's evidence.

`scripts/carry_forward.py --site URL_OR_DIR --out DIR` copies the results files a 1.4 site lists in `engines[].data`, byte for byte. It refuses any file that is not the run the matrix lists. Rebuilding from those files with a new attempt record changes the attempt fields and nothing else about the evidence.

The nightly workflow does not pass an attempt record yet, so the published matrix has `null` attempt fields and a failed night still publishes nothing ([publishing notes](../docs/PUBLISHING.md#troubleshoot-a-stopped-nightly)). Staleness works without it.

### Disputed results (1.5)

Some replay verdicts may not describe what a user of that engine gets. The harness may have taken another route than the server, or it is unverified that the model writes that input. We keep publishing those results, labelled, and base no headline on them.

A cell or model row with such results has a `disputed` object. It is absent otherwise.

| Field | Meaning |
|---|---|
| `counts` | Disputed cases by the status they got (`pass`, `soft_pass`, `fail`). They are **not** in the row's `counts`, `pass_rate`, `checks`, `stress_failures` or `evidence`. Adding them to `counts` gives what the run recorded. |
| `headline_withheld` | `true` when the disputed cases would change `status`. There is then no verdict: `status` is `unsupported` and `pass_rate` is `null`. |
| `reasons` | `[{id, count, reason, url}]`, most cases first. A case can have two reasons, so these counts can add up to more than `counts`. |

**Why a headline can be withheld.** Leaving out only the contested failures would turn some rows into a pass. DeepSeek-V3-0324 on llama.cpp passes 4 cases, none of which expects a call, and its 16 disputed cases fail. "Pass" would be as wrong as "fail", so the row gives no verdict. The same holds for a pass that rests on disputed cases.

**Why `status` has no `disputed` value.** Readers of schema 1.0 to 1.4 reject a matrix with an unknown status. For them a withheld row reads as "no verdict", which is true. The site, badges and the `lookup` table say "disputed" or "no verdict". In `lookup --json` and the MCP tool, read `disputed` next to `status`. It is `null` when nothing is disputed.

The list is [`src/canitoolcall/disputed.json`](../src/canitoolcall/disputed.json). Each entry has a `reason`, a `url` with the evidence, and one of these scopes:

- `engine`, `engine_versions` and `fixtures`: those cases on that engine, for every model that uses them.
- `engine`, `engine_versions` and `models`: only those models' shared cases on that engine. The model that was replayed keeps its result.
- `engine: "*"` and `fixtures`: those cases on every engine, when the fixture itself is in doubt.

Harness errors and unsupported cases are never disputed, because they claim nothing about a parser. Remove an entry once the cause is fixed or a live test settles it. When an engine's pin moves, a test fails until someone checks whether each of its entries still holds. Results files are never changed, and `compare`, `run` and the pytest plugin ignore the list.

### Aliases (1.6)

Many models ship another model's chat template and tokenizer unchanged: Qwen3-14B has the files of Qwen3-0.6B. `aliases` lists such repos, so that `lookup` can answer for them. [`fixtures/aliases.json`](../fixtures/aliases.json) is the source, written by [`scripts/fixtures/aliases.py`](../scripts/fixtures/aliases.py). The script compares hashes and never names.

| Field | Meaning |
|---|---|
| `repo`, `revision` | The untested repo and the revision that was compared. |
| `model`, `model_revision` | The reference model and the revision its fixtures use. |
| `basis` | `same_template`: all three hashes below are equal. Ignore rows with a value you don't know. |
| `template_sha256` | The chat template. |
| `tokenizer_sha256` | `tokenizer.json`. |
| `tokenizer_config_sha256` | `tokenizer_config.json` without its chat template, as JSON with sorted keys. |

If a repo matches only at an older revision, it is listed only if both repos were also identical at their current revisions when the script ran. Ollama tags and GGUF files are never in the table.

For a repo in the table, `lookup --json` and the MCP tool return the rows of `model`, with `matched_by` `same template` and the table row as `alias`. All its evidence counts as `shared`, because the repo itself was never replayed. Equal files mean equal prompts and equal token IDs for equal text. They don't show that an engine picks the same parser: one that chooses by model name or architecture may not.

### Failing fixtures (1.6)

A model row's `failing_fixtures` lists the IDs of its cases with status `fail`, sorted, at most 20. `counts.fail` is the total. Disputed cases are not in either. Each ID is on the row's `page`, and every result is in the file that `engines[].data` names.

### Findings (1.6)

A finding is a parser bug with a confirmed cause. Each one has a page with the symptom, cause, known workaround, upstream thread and a replay command. [`findings.json`](../src/canitoolcall/findings.json) is the source. It names the fixtures that show the bug and the engines where we confirmed the cause, but not where it fails now. The site works that out from the results each time it is built.

The top-level `findings` is `[{id, title, page}]`. The `page` is `findings/<id>.html`. It has no engine version, and an `id` is never renamed or removed, so you can link to it. A bug that no tested version shows any more keeps its page, which then says so. A matrix built without the fixtures of a finding leaves it out.

The `findings` of a cell or model row lists the `id`s that apply: the engine has a confirmed cause, and at least one of the finding's fixtures fails in that row and is not disputed. An empty list means no failure is explained, not that there is none. Another engine that fails the same fixture is shown on the page, but not listed in its row, because the cause may differ.

## `badges/`

`canitoolcall matrix` also writes [shields.io endpoint](https://shields.io/badges/endpoint-badge) JSON next to the site. This layout is a stable public contract (READMEs embed these URLs); changing it needs a changelog entry. The directory is rebuilt on every build, so files for removed engines or families disappear.

| Path | Content |
|---|---|
| `badges/<engine>/<family>.json` | one cell of the engine's newest version |
| `badges/<engine>.json` | summary of the engine's supported families |
| `badges/<engine>/<family>/<model>.json` | one model of that cell, from its `cells[].models` row |
| `badges/<engine>/<family>/<model>.html` | a link page that redirects to the model's page (or, without a verified row, the cell's page) |

`<model>` is the model page's file name without `.html`: the sanitized repository ID, a hyphen and the first 12 hex digits of its SHA-256. Every model in the cell's rows or in `family_info` gets both files.

Every JSON file has exactly the fields `schemaVersion` (`1`), `label`, `message` and `color`.

- Cell: `label` is `<family> on <engine>`; `message` is `<status> · <P>/<N> strict pass` (P strict passes over N supported cases; `<status>` is `pass`, `soft pass`, `fail` or `error`, the worst over supported cases), or just `unsupported` when N is 0.
- Engine: `label` is the engine name; `message` is `<P>/<N> families pass` over supported families, or `unsupported`.
- Model: `label` is `<repository name without org> on <engine>`; `message` is `<status> · <S>/<T> scored · <basis>`, where S counts the row's `pass`, `soft_pass` and `fail` cases, T all of its cases, and `<basis>` is the row's `evidence.basis` (`direct`, `shared` or `mixed`). With S = 0 the basis is omitted (`unsupported · 0/22 scored`). Without a row, `message` is `unverified` when `fixtures_digest_matches` is false and `no model result` otherwise.
- Disputed cases are in none of these numbers. A badge that left some out ends with ` · <D> disputed` (D counts cases, or families without a verdict on an engine badge). When the headline is withheld, `message` is `no verdict · <D> disputed` and `color` is lightgrey.
- `color` follows the status (the worst one for an engine): `pass` brightgreen, `soft pass` yellowgreen, `fail` red, `error` orange, `unsupported` lightgrey. A model badge with basis `shared` and status `pass` or `soft pass` is blue, and a model badge without a row is lightgrey.
- Only the newest version of each engine (latest `run_at`, as in `cells`) has badges; the URL does not contain the version.

To embed a badge, copy the Markdown snippet from the "Badges" section of a cell page or the "Badge" section of a model page. For the published site it looks like this:

```md
![qwen3-hermes on vllm](https://img.shields.io/endpoint?url=https%3A%2F%2Fredd34.github.io%2Fcanitoolcall%2Fbadges%2Fvllm%2Fqwen3-hermes.json)
![vllm](https://img.shields.io/endpoint?url=https%3A%2F%2Fredd34.github.io%2Fcanitoolcall%2Fbadges%2Fvllm.json)
```

A family badge covers every fixture in the family, so it can overstate what was tested for one model. For a model card, use the model badge, linked to its `.html` page so the link survives a pin bump. For a fork, replace the site URL with yours, percent-encoded. Snippets use the URL given to `canitoolcall matrix --site-url URL`, or the published site's URL without it.

## Probe summary JSON

`probe --summary-json PATH` and the [GitHub Action](../docs/github-action.md) produce the same JSON object, both since 0.4.0.
Use `-` as the CLI path to write JSON to stdout and counts to stderr.
The summary has its own version, separate from the matrix and fixture schemas.

| Field | Contract |
|---|---|
| `schema_version` | String `"1.0"`. |
| `summary` | Integer counts for `pass`, `fail`, `error` and `skip`, including zeros. Count every outcome once. |
| `outcomes` | Nonempty array. Each row has only the five fields below. |

Each row identifies a built-in `scenario_id`, an `api` (`chat` or `responses`), a boolean
`stream`, a `check` and a `status` from the four count keys. The first four fields
together are unique. For the current scenario list and validation, see
[`summary_report`](../src/canitoolcall/probe_summary.py).

A `scenario` row judges one request, except `call-id-roundtrip`, which judges a
two-request sequence: the first reply's call IDs, then the reply to scripted
results sent back under those IDs. Its comparison uses the first replies. A `stream_equals_nonstream` row has `stream: true`
and compares the structure of the two replies. It adds one check without sending
another request. A structural match can pass when a value is wrong. Request errors
count as `error` and skip the comparison. Warnings do not change counts. The Action
can run an older CLI, so confirm its version before comparing runs.

The summary omits model and endpoint identity, timing, warnings, raw responses,
reasoning, tool arguments and error messages. Confirm the model and engine pin
separately. For local diagnosis, `probe --json PATH` produces a detailed report
that may contain sensitive data. Choose one output mode per invocation.
