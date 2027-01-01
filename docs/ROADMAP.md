# Roadmap

Written 2026-12-22, after 0.4.0. The tasks are in the [backlog](../WISHLIST.md). Dates and thresholds here are judgement, set in advance so that we can tell whether the plan worked.

## Goal for the next eight weeks

**Every failure we publish can be defended, and reaches the people who can fix it.**

A maintainer who disputes a result should find the raw tokens, the engine version, the server route and the cause. A developer should learn whether their version has the bug and what to do. Success is something that happens outside this repository: an engine runs our cases, or a bug we reported is replayed as fixed in a release.

## Why this goal

A full audit on 2026-12-22 found a sound corpus and a weaker step from corpus to verdict.

- **The corpus holds up.** All 588 fixtures regenerate byte for byte, and no sampled expected parse was wrong.
- **Some verdicts do not.** 66 scored Ollama cases replay a parser that the Ollama library's Qwen3 and DeepSeek-V3.1 models do not select. 34 llama.cpp failures contain tokens that the server's own grammar would reject. See [known fidelity limits](DESIGN.md#known-fidelity-limits).
- **No verdict has been compared with a live engine.** That is the main open question about the method.
- **The llama.cpp pin dates from September.** Its parsers have been reworked since. (So did the Ollama pin, until it moved to v0.40.26 on 2027-01-01.)
- **One failing case marks a whole family as failed.** 49 of 51 scored cells on the live matrix say `fail`, so the grid hides which failures matter.
- **Few people visit, but the right ones respond.** GitHub counted 7 unique visitors in 14 days. Meanwhile two bugs we reported were fixed in SGLang 1.0.1, an Ollama PR author reworked a fix after our replay, and an outside research project uses the fixtures.

## Where we are different

Live-server testing is well covered by other projects. Replaying vLLM and SGLang parsers offline is not unique either: NVIDIA's [frontend-crates](https://github.com/ai-dynamo/frontend-crates) records them against its own authored cases. What we add is a source for every fixture (official template, engine test or bug report), token IDs, and the engines people run locally, Ollama and llama.cpp. New work should build on those.

## Plan

At most two changes that alter published verdicts are open at once, because each needs careful review.

| Weeks | Outcome | Items |
|---|---|---|
| 1–2 | **Stop being wrong.** Disputed results are labelled everywhere. A status cannot change unnoticed. Open contributor and upstream work is answered, and finished issues are closed. | Q01 (done), Q02 (done), V03, C12 |
| 2–4 | **Be current.** SGLang 1.0.1 comes first, by week 3. Then an Ollama release tag, with models replayed on the route the library selects. Known gaps in the checks are closed. | C13 (done), C01, C02, Q05 |
| 1–6 | **Check against reality.** A first live test on the disputed Mistral cases, then a published comparison of the same tokens, live and offline. | Q03, Q04 |
| 4–8 | **Get used.** About ten finding pages that can be linked from an upstream issue, one test file offered to one engine, and Qwen4. | E12, I02, C14 |

Q06, C15, I08 and I11 fit in between. Rows under "Next" in the backlog come after this plan. If time runs short, Qwen4 is cut first. The live comparison is not cut.

**What the live comparison can show.** The same parser code on the same tokens should agree almost by construction. The useful results are the exceptions: the wrong route, a grammar that prevents the input, stop tokens, token batching, and whether models ever write what a fixture contains. So we publish how many failing fixtures are reachable on a live server, not only an agreement rate.

## Not now

- **Frozen:** new features for the probe, the MCP server, the GitHub Action, badges and the site layout. Wrong results in them still get fixed.
- **Waiting for a reason:** hosted MCP, editor plugins, a provider matrix, engine main-branch columns, regression-only CI, and more model families after Qwen4.
- **llama.cpp harness port:** its chat code was refactored again on 2026-12-21. The column is labelled until the port is worth doing. The live Mistral test (Q03) does not need it.
- **Triage of the December snapshot:** vLLM and SGLang have moved since, and Ollama is about to. We triage a fresh snapshot, starting with the failures we publish or report.
- **Promotion:** nothing beyond answering people who already have the problem.

## How we will decide

| When | Continue if | Otherwise |
|---|---|---|
| Week 3 | Q01, Q02 and C13 are done | Drop Qwen4 from this plan |
| Week 6 | For each engine checked live, at least 9 in 10 well-formed calls agree, and we can explain the rest | Withdraw that engine's verdicts until the cause is fixed |
| Week 8 | One engine maintainer has merged, asked for or reviewed our cases, or someone outside has used a finding | Keep the corpus, the pytest plugin and the fix verifier, and stop investing in the matrix |

We keep a dated record of public links, consenting pilots and fixes verified in releases (I08). No telemetry.

## Later, if the plan works

- **"Is it the parser or the model?" on more engines.** [`canitoolcall replay`](replay.md) answers it for vLLM and SGLang. Ollama comes after its route selection (C02).
- **Real generations in the corpus.** A small reviewed set, recorded during the live comparison (Q04), then more where renders miss a common form.
- **Upgrade answers without a replay.** `canitoolcall compare` already shows what changed between two results files. Publishing results for older engine versions would let people check an upgrade without running anything.
