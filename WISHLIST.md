# CanIToolCall work backlog

Updated 2026-12-22. The [roadmap](docs/ROADMAP.md) explains the order. This file lists open work only. Finished work is in the [changelog](CHANGELOG.md).

## How to take an item

1. Pick an ID. Check its **After** column, linked issues and open PRs for overlap, then say on the issue or in a draft PR that you are working on it.
2. Follow [CONTRIBUTING.md](CONTRIBUTING.md), or [AGENTS.md](AGENTS.md) if you are an agent. Keep one item per PR.
3. Hand over what **Done when** asks for, with exact versions, supported and unsupported counts, what you did not check, and any AI assistance.
4. Remove the row in the PR that finishes it. If you are blocked, write down the missing input. Never change an expected parse to get a pass.

**P0** blocks the next release. **P1** is planned: rows under "Now" first, then "Next". **P2** is useful and unplanned. **S** is hours, **M** about a day, **L** several days.

Good places to start without an engine setup: **E11**, or **P08** apart from its two live runs. With one: **C15**.

## Now: results we can defend

| ID | Work item | Priority | Size | After | Done when |
|---|---|---|---|---|---|
| Q01 | Label disputed results | P0 | M | — | A committed file marks results as `disputed`, by fixture and engine or by model and engine for shared evidence, each with a reason and link. The site, `matrix.json`, lookup and MCP show the label and leave those cases out of headline counts. It covers the 34 llama.cpp cases (DeepSeek-V3-0324, Mistral-Small-3.2, Mistral-7B-v0.3), DeepSeek-V3.1 on llama.cpp, the 66 Ollama cases (Qwen3, DeepSeek-V3.1), the shared Devstral-Small-2 evidence on Ollama, and the two unverified `[CALL_ID]` fixtures. A test rejects unknown IDs. The November triage names EOS, not BOS, as the Mistral-Small-3.2 cause. Each engine shows its pin's release or commit date beside the run date. |
| Q02 | Stop unexplained status changes | P0 | M | — | The nightly compares each report with the last published one by fixture ID, building on [`canitoolcall compare`](docs/comparing-versions.md). With the same engine pin and fixture digest, any status change blocks publication unless a committed file acknowledges it. With a changed pin or corpus, the job summary lists the changes. Tested with an all-fail and an all-unsupported report, which both pass today. |
| Q03 | Live test of the disputed Mistral cases | P1 | M | — | A local `llama-server` built at our pin runs Mistral-7B-v0.3, and Mistral-Small-3.2 if it fits. Raw tokens, generated grammar and parsed reply are saved from the same generation, for about 30 prompts. The write-up says whether the published failures occur. |
| Q04 | Compare live and offline results | P1 | L | Q03, C01 | A protocol is fixed first. Then Ollama and one Python engine run small models locally, and the same tokens are replayed offline. We publish agreement, every exception with its cause, and how many failing fixtures are reachable live. Results record whether the engine attaches a grammar by default. 20 to 30 reviewed outputs join the corpus with provenance type `recorded`. |
| Q05 | Close gaps in the checks | P1 | M | — | A fixture that accepts only `no_tool_calls` fails when markup leaks into content. A parser that discards all output no longer gets a strict pass on every malformed or truncated case. The same truncation behaviour gets the same status in each family. The release notes list every changed cell. |
| Q06 | Test how adapters drive their engines | P1 | L | — | The five engine tests that failed in the 2026-12-21 nightly pass, and engine test failures then block publication. A broken adapter is caught before merge: fake-harness tests for Ollama like the ones for llama.cpp, and for Python engines a job that runs only the changed adapter's engine. A test compares our parser maps with what the pinned engine selects. An exception in our own setup is `error`, and an engine parser that repeatedly crashes or hangs is an engine failure. |

## Now: current engines

One engine per PR. Replay the same corpus before and after, and explain the full diff.

| ID | Work item | Priority | Size | After | Done when |
|---|---|---|---|---|---|
| C12 | vLLM Rust frontend: finish the column | P1 | S | — | The adapter landed in [#107](https://github.com/redd34/canitoolcall/pull/107). The site names the frontend of each vLLM column and says which one plain `vllm serve` uses at that release. The `special` strategy is replayed and models without a chat template are on an exact list ([#112](https://github.com/redd34/canitoolcall/pull/112)). The changed counts are explained. |
| C13 | SGLang 1.0.1 | P1 | S | Q02 | The adapter sets `_uses_mistral_common_tokenizer` the way the server does. A Linux run has no harness errors. The Gemma 4 guide and the [upstream reports](docs/upstream-reports.md) say what is fixed. Links to the 1.0.0 result pages still work or redirect, because the README on PyPI uses one. |
| C01 | Ollama release pin | P1 | M | Q02 | The pin is a release tag (v0.40.25 or later), and docs and site show the tag. |
| C02 | Ollama route selection · [#8](https://github.com/redd34/canitoolcall/issues/8) | P1 | L | C01 | Each model follows the route in a pinned table of Ollama library manifests. Qwen3 and DeepSeek-V3.1 leave the disputed list. Llama 3.3 and the Mistral models that use Ollama's template parser are scored. Models on the native-chat route, including Qwen3-4B-Instruct-2507, are replayed on it or are unsupported with that reason. Cloud-only models have their own unsupported reason. |
| C14 | Qwen4 | P1 | M | C13, C01 | Fixtures are rendered from the vendor's `encoding_qwen4.py` at a pinned revision and cross-checked with its reference parser. They include markup inside arguments, empty values and CRLF. Replayed on SGLang and Ollama first, and on vLLM once a release has the parser. |
| C15 | Known configuration gaps | P1 | M | — | mlx-lm replays MiniMax, which the pinned version supports. The November triage no longer blames SGLang for `mistral/llamacpp-ministral3-marker-in-reasoning`, which was our configuration gap ([#105](https://github.com/redd34/canitoolcall/pull/105)). transformers replays the Mistral repos that now ship a `response_template`, and its unsupported reason for Qwen says that `serve` has built-in templates we do not replay. |

## Now: reach the people who can fix it

| ID | Work item | Priority | Size | After | Done when |
|---|---|---|---|---|---|
| V03 | Recheck ollama#18663 · [#37](https://github.com/redd34/canitoolcall/issues/37) | P1 | M | — | The PR is replayed at its current head (`6a6a3cf2` on 2026-12-22) against the merge base, and the result is on #37 with both SHAs and the unsupported count. Needs Go, CMake and the GLM vocab file. |
| E12 | Finding pages | P1 | L | Q01 | About ten confirmed findings each have a permanent URL with symptom, cause, tested versions, "fails in" and "passes in", a workaround if known, the upstream link and a replay command. Lookup links to them. Start with marker text inside arguments and `None` returned as a string. |
| I02 | Offer a test to one engine | P1 | M | Q05 | First, the pytest plugin fails on an unknown family or tag instead of exiting 0. Then one small file of sourced cases and one native test, streaming included, with known failures marked, is offered to a project that merges outside parser work. Ask first. A person submits it. Record the setup cost and the decision. |
| I08 | Record outside use | P1 | S | — | A dated list of public links, pilots and fixes verified in releases, with GitHub traffic saved weekly because GitHub keeps 14 days. |
| I11 | Compare coverage with frontend-crates | P1 | S | — | A short note says which vLLM and SGLang scenarios each corpus has and the other lacks, and whether to contribute cases there. |

## Next

| ID | Work item | Priority | Size | After | Done when |
|---|---|---|---|---|---|
| E11 | Answer for the names people type | P1 | M | — | Models whose chat template and tokenizer are identical to a covered model resolve to it, as `shared`, from a table with pinned hashes. An unknown model lists tested siblings, labelled as not a result for that model. A partial match no longer prints a family `fail` without that caveat. |
| E13 | A headline that carries information | P1 | M | Q01, Q05 | Cells lead with counts such as "43 of 46 ordinary cases", with recovery and history-only forms listed apart. The ordinary set is defined by tags, for reasons of format and not of results. One-token and multi-token streaming are shown separately. |
| R02 | Fresh snapshot with triage | P1 | L | C13, C02, Q05 | One snapshot at the current pins. November findings carry over where the failure is identical, and are marked as carried. Published and reported failures are triaged first. The rest are counted as unreviewed. |
| P08 | Fix wrong probe results | P1 | M | — | Leaked MiniMax and Seed-OSS markers, emptied argument values and cut-off replies no longer pass. A malformed reply is a failure, not a traceback. The key never goes through a proxy for a loopback server. Loopback servers get one request at a time by default. One run each on a real Ollama and `llama-server` is recorded. |
| N10 | Harden the release | P1 | S | — | `check_release.py` fails on mismatched versions or missing notes. Build tools are pinned. The maintainer sets a rule that release tags cannot be moved, except `v0`. |
| C06 | MiniMax M3 · [#4](https://github.com/redd34/canitoolcall/issues/4), [PR #66](https://github.com/redd34/canitoolcall/pull/66) | P1 | M | License decision | If M3 fixtures may ship, the PR is rebased and replayed on current pins. If not, it is closed and its separate SGLang rule fix is kept. |
| C03 | llama.cpp pin and harness port | P2 | L | Q03 | The harness builds on a release tag and records whether the server's grammar allows each fixture. MiniMax and a PR verification ([#22](https://github.com/redd34/canitoolcall/issues/22)) are run on it. |
| C10 | Explicit finish handling · [#9](https://github.com/redd34/canitoolcall/issues/9) | P2 | M | C02 | Adapters other than SGLang and llama.cpp honour `finish`, or state why they cannot. |
| C09 | Llama 4 template · [#6](https://github.com/redd34/canitoolcall/issues/6) | P2 | M | — | An authoritative, redistributable template with pinned provenance, or the blocker written down. |
| N09 | Show failed nights | P2 | M | — | The nightly publishes a failed attempt without touching the last good results. The site works out its own age in the browser. |

## Waiting for someone who needs it

Not planned. Open an issue if one of these would help you, and say how.

- **Runtime recipes (T01–T07):** LM Studio, mlx-lm, llama-cpp-python, KoboldCpp, Jan, TabbyAPI and one hosted provider. Each needs someone who runs it.
- **I03, I05:** a GitHub Action pilot with a runtime owner, and watching five newcomers use the site.
- **C11:** a check on native Windows.
- **I04, E10:** CI that fails only on regressions, and a small static index of results.
- **N08, P07:** splitting `matrix.py` and `probe.py`. Do it when a change needs it.
- **H01 to H04:** [engine main-branch columns](docs/DESIGN-main-branch-columns.md) ([#25](https://github.com/redd34/canitoolcall/issues/25)), [provider observations](docs/DESIGN-provider-matrix.md), hosted MCP and editor plugins.

## Retired IDs

IDs are never reused. Finished: A01–A05, C04, C05, D01–D05, E01–E09, I01, I06, I07, N01–N07, P01–P06, R01, R03, R04. Merged into other rows: A06 (docs cleanup), C07 and V02 (C03), C08 (C02), D06 (R02), V04 (C13). Dropped: V01, because vLLM deleted the file that PR changes, and I09, because promotion is on hold.

## Other ways to help

[Report a surprising result](https://github.com/redd34/canitoolcall/issues/new/choose) with a public fixture ID or a sanitized example, suggest a missing model with a source for its format, or tell us which result informed a decision. You can also [star or watch the repository](https://github.com/redd34/canitoolcall) to follow releases.
