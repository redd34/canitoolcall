# Upstream reports

The parser bugs this project reported to inference engines, and the findings we have not reported yet. Check this page before you file anything.

**Last checked: 2027-01-01.** The states below were read on GitHub that day. "Has conflicts" means GitHub could not merge the PR without a rebase. An issue marked "closed by the inactivity bot" was closed automatically. GitHub shows it as completed, but that says nothing about a fix.

"Our result" is the listed fixture's status on SGLang 1.0.1 in a local replay on 2026-12-27, and on vLLM 0.36.0 and Ollama v0.40.26 in local replays on 2027-01-01. "Open" and "closed" are the state on GitHub. The two can disagree.

## Reported

On 2026-09-26 we opened 7 issues and added a repro or a fix check to 12 existing threads.

### vLLM

| Thread | Finding | Fixture | Our result | State | Checked |
|---|---|---|---|---|---|
| [vllm#58824](https://github.com/vllm-project/vllm/issues/58824) (ours) | `llama3_json` streaming drops an answer that starts with `{` | [`llama/l3-json-answer-not-a-call`](../fixtures/llama/l3-render.jsonl) | fail | Open. Fix [#71154](https://github.com/vllm-project/vllm/pull/71154) is open and has conflicts. The older fix [#58829](https://github.com/vllm-project/vllm/pull/58829) is open too, has conflicts, and changes a file that v0.34.0 deleted | 2027-01-01 |
| [vllm#58825](https://github.com/vllm-project/vllm/issues/58825) (ours) | gpt-oss: a stray header becomes a tool call with a bogus name | [`gpt-oss/llamacpp-stray-commentary-header`](../fixtures/gpt-oss/imported.jsonl) | pass | Open, although the fixture passes on 0.34.0, 0.35.0 and 0.36.0. Fix [#59225](https://github.com/vllm-project/vllm/pull/59225) is open | 2027-01-01 |
| [vllm#48020](https://github.com/vllm-project/vllm/issues/48020) | DeepSeek V3/V3.1: a call is lost when one delta holds several special tokens | [`deepseek/v3-single-call`](../fixtures/deepseek/v3.jsonl) | fail | Open. Fix [#48636](https://github.com/vllm-project/vllm/pull/48636) is open and has conflicts. [#74100](https://github.com/vllm-project/vllm/pull/74100), for a related V3.1 loss, is open | 2027-01-01 |
| [vllm#47906](https://github.com/vllm-project/vllm/issues/47906) | Gemma 4: nested numbers and booleans come back as strings | [`gemma4/nested-objects-and-arrays`](../fixtures/gemma4/edge.jsonl) | fail | Open. Fix [#69704](https://github.com/vllm-project/vllm/pull/69704) is open. [#47909](https://github.com/vllm-project/vllm/pull/47909) was closed unmerged by the inactivity bot | 2027-01-01 |
| [vllm#56263](https://github.com/vllm-project/vllm/issues/56263) | Non-streaming drops text after a call | [`qwen3-xml/bug-coder-text-after-call`](../fixtures/qwen3-xml/imported.jsonl) | fail | Open. Fix [#72084](https://github.com/vllm-project/vllm/pull/72084) is open and covers the engine-based parsers only. [#55199](https://github.com/vllm-project/vllm/pull/55199) was closed unmerged | 2027-01-01 |
| [vllm#57826](https://github.com/vllm-project/vllm/issues/57826) | A missing closing tag drops the last argument | [`glm/glm47-missing-last-close-arg-value`](../fixtures/glm/truncated-malformed.jsonl) | fail | Open. GLM fix [#58418](https://github.com/vllm-project/vllm/pull/58418) is open and has conflicts | 2027-01-01 |

### SGLang

| Thread | Finding | Fixture | Our result | State | Checked |
|---|---|---|---|---|---|
| [sglang#41315](https://github.com/sgl-project/sglang/issues/41315) (ours) | gpt-oss: calls are missed when they come first, lack `<\|constrain\|>json`, or name the recipient in the role header | [`gpt-oss/harmony-test-channel-first-constrain-adjacent`](../fixtures/gpt-oss/imported.jsonl) | fail | Closed by the inactivity bot. Fix [#44780](https://github.com/sgl-project/sglang/pull/44780) is open | 2027-01-01 |
| [sglang#41316](https://github.com/sgl-project/sglang/issues/41316) (ours) | Gemma 4: `null` and exponent numbers become strings | [`gemma4/numeric-arguments`](../fixtures/gemma4/edge.jsonl) | pass | Fixed in 1.0.1 by [#48034](https://github.com/sgl-project/sglang/pull/48034). The issue had been closed by the inactivity bot | 2027-01-01 |
| [sglang#41317](https://github.com/sgl-project/sglang/issues/41317) (ours) | DeepSeek V3.2/V4: whitespace is stripped from string values | [`deepseek/v32-unescaped-string-value`](../fixtures/deepseek/v32.jsonl) | pass | Fixed in 1.0.1 by [#53065](https://github.com/sgl-project/sglang/pull/53065). The issue had been closed by the inactivity bot | 2027-01-01 |
| [sglang#31915](https://github.com/sgl-project/sglang/issues/31915) | Several detectors lose data at chunk boundaries | [`deepseek/v3-text-before-call`](../fixtures/deepseek/v3.jsonl) | fail | Closed by the inactivity bot. 1.0.0 fixes most cases ([#50615](https://github.com/sgl-project/sglang/pull/50615)). The rest is [below](#sglang-1) | 2027-01-01 |
| [sglang#35083](https://github.com/sgl-project/sglang/issues/35083) | GLM-4.5: non-streaming reasoning keeps a literal `<think>` | [`glm/glm45-single-call`](../fixtures/glm/glm45-render.jsonl) | fail | Closed by the inactivity bot, not fixed in 1.0.1. Fixes [#52110](https://github.com/sgl-project/sglang/pull/52110) (has conflicts) and [#60116](https://github.com/sgl-project/sglang/pull/60116) are open | 2027-01-01 |
| [sglang#35562](https://github.com/sgl-project/sglang/issues/35562) | Llama 3: a leading JSON object is deleted from the answer | [`llama/l3-bug-leading-json-object-in-content`](../fixtures/llama/imported.jsonl) | fail | Closed by the inactivity bot, not fixed in 1.0.1. Fix [#35608](https://github.com/sgl-project/sglang/pull/35608) (non-streaming only) was closed unmerged. [#60787](https://github.com/sgl-project/sglang/pull/60787) is open for a related streaming loss ([#60783](https://github.com/sgl-project/sglang/issues/60783)). A tester there says this non-streaming case remains | 2027-01-01 |

SGLang 1.0.1 fixes both threads marked "Fixed" above. It also fixes [`gemma4/parallel-three-calls`](gemma4-streaming.md), which [someone else reported](#threads-we-have-not-posted-in). The other four fixtures above still fail.

The pull requests that fixed our two issues name them, but neither mentions this project, so we claim no credit.

### Ollama

| Thread | Finding | Fixture | Our result | State | Checked |
|---|---|---|---|---|---|
| [ollama#18658](https://github.com/ollama/ollama/issues/18658) (ours) | GLM-4.7: a newline at either end of an argument is stripped | [`glm/glm47-significant-whitespace`](../fixtures/glm/glm47-render.jsonl) | pass | Open, although the fixture passes on v0.40.26. It failed at `7af39318` | 2027-01-01 |
| [ollama#18659](https://github.com/ollama/ollama/issues/18659) (ours) | GLM-4.7: `</tool_call>` inside an argument ends the call | [`glm/glm47-marker-in-arguments`](../fixtures/glm/glm47-render.jsonl) | fail | Open. Fixes [#18663](https://github.com/ollama/ollama/pull/18663) and [#20900](https://github.com/ollama/ollama/pull/20900) are open. Both make the fixture pass ([replays](#ollama-glm-fix-prs)) | 2027-01-01 |
| [ollama#18390](https://github.com/ollama/ollama/issues/18390) | Gemma 4: an object key with spaces loses the call. v0.40.26 returns an error, `7af39318` returned nothing | [`gemma4/bug-ollama-18390-key-with-spaces`](../fixtures/gemma4/bug-reports.jsonl) | fail | Open. Passes on `main` since [#20239](https://github.com/ollama/ollama/pull/20239) (merged 2026-12-29), not on v0.40.26. Older fixes [#18398](https://github.com/ollama/ollama/pull/18398) and [#18400](https://github.com/ollama/ollama/pull/18400) are open and have conflicts | 2027-01-01 |
| [ollama#18354](https://github.com/ollama/ollama/issues/18354) | Gemma 4: a string placeholder collision loses the call. v0.40.26 returns an error, `7af39318` returned nothing | [`gemma4/many-strings-then-string-array`](../fixtures/gemma4/edge.jsonl) | fail | Open. Passes on `main` since [#20239](https://github.com/ollama/ollama/pull/20239) (merged 2026-12-29), not on v0.40.26. Older fix [#18355](https://github.com/ollama/ollama/pull/18355) is open and has conflicts | 2027-01-01 |
| [ollama#18421](https://github.com/ollama/ollama/issues/18421) | qwen3-coder: numbers outside int64 change value | [`qwen3-xml/bug-coder-number-outside-int64`](../fixtures/qwen3-xml/imported.jsonl) | pass | Open, although the fixture passes on v0.40.26. It failed at `7af39318`. Fix [#18422](https://github.com/ollama/ollama/pull/18422) was closed unmerged. [#18341](https://github.com/ollama/ollama/pull/18341) is open and has conflicts. `main` also has [#21174](https://github.com/ollama/ollama/pull/21174), which keeps the exact number text and is not in v0.40.26 | 2027-01-01 |
| [ollama#16075](https://github.com/ollama/ollama/pull/16075) (fix PR) | Gemma 4: marker text in a string ends the call | [`gemma4/marker-in-arguments`](../fixtures/gemma4/edge.jsonl) | fail | Open, with conflicts. The fixture passes on `main` since [#20239](https://github.com/ollama/ollama/pull/20239), not on v0.40.26 | 2027-01-01 |
| [ollama#18340](https://github.com/ollama/ollama/pull/18340) (fix PR) | qwen3: marker text in a string ends the call | [`qwen3-hermes/marker-in-arguments`](../fixtures/qwen3-hermes/edge.jsonl) | pass, on the library model's `tools` parser. The built-in `qwen3` parser this PR changes failed it | Closed unmerged. Its change moved to [#19563](https://github.com/ollama/ollama/pull/19563), which is open and has conflicts | 2027-01-01 |

"Passes on `main`" comes from an unofficial partial replay of `f612236e` on 2027-01-01. #20239 does not name these Gemma 4 threads, and they are still open. It also adds a grammar for Gemma 4 tool calls, which our replay does not apply.

#### Ollama GLM fix PRs

On 2026-11-15 we posted a regression and a suggested patch on [ollama#18663](https://github.com/ollama/ollama/pull/18663). Its author pushed a new version on 2026-12-20. We replayed it and the newer [#20900](https://github.com/ollama/ollama/pull/20900) on 2027-01-01 with `scripts/verify_upstream_pr.py --family glm` (full source builds, macOS arm64). In both, the base is also the merge base.

| PR | Base | Head | Fixtures | Base result | Head result | Regressed |
|---|---|---|---|---|---|---|
| [#18663](https://github.com/ollama/ollama/pull/18663) | `8a71c43b48a2f3adc89651b62d0ee95060f08cea` | `6a6a3cf2c8895f019ebb73f6e576c1d259adb75a` | 33 tested, 21 more unsupported | 30 pass, 3 fail | 31 pass, 2 fail | 0 |
| [#20900](https://github.com/ollama/ollama/pull/20900) | `74d2531df97827c4dad9e3fd1d4954eadd41d9c4` | `985142e9d693d20c2b0401f517e610b8bd20823e` | 33 tested, 21 more unsupported | 30 pass, 3 fail | 31 pass, 2 fail | 0 |

Both PRs fix `glm/glm47-marker-in-arguments`. `glm/glm47-missing-last-close-arg-value`, which regressed in the first version of #18663, passes on both. The corpus does not tell the two PRs apart, but these hand-written inputs do. Each was sent whole and one character at a time, straight to the parser as text:

| Input | Both bases | #18663 | #20900 |
|---|---|---|---|
| Two `get_weather` calls, the first value unclosed | both calls | **the first call is lost** | both calls |
| Two `get_weather` calls, both values unclosed | both calls | **the second call is lost** | both calls |
| `get_weather`, then `write_file`, the first value unclosed | both calls | **one `get_weather` call** with markers and the second call's arguments in it | both calls |
| An unclosed value, `</tool_call>`, then text | the call and the text | **an error** | the call and the text |
| A complete call quoted inside a value | wrong | wrong, the same | right |

These inputs are derived, not recorded from a model. We have not posted this upstream. Details are in [#37](https://github.com/redd34/canitoolcall/issues/37).

### Threads we have not posted in

Other people reported these. We have a matching fixture and have added nothing to the thread.

| Thread | Fixture | Our result | State on 2027-01-01 |
|---|---|---|---|
| [vllm#48294](https://github.com/vllm-project/vllm/issues/48294) | [`llama/l3-bug-whole-call-single-delta`](../fixtures/llama/imported.jsonl) | pass | Open. Fix [#48295](https://github.com/vllm-project/vllm/pull/48295) is open and has conflicts |
| [vllm#56840](https://github.com/vllm-project/vllm/issues/56840) | [`llama/l4-bug-leading-underscore-identifier`](../fixtures/llama/imported.jsonl) | fail | Open. Fix [#56846](https://github.com/vllm-project/vllm/pull/56846) is open and has conflicts |
| [vllm#77210](https://github.com/vllm-project/vllm/issues/77210) | [`llama/l3-bug-type-function-key-first`](../fixtures/llama/imported.jsonl) | pass on the Python frontend. Not replayed on the Rust one, where the issue reports it | Open. Fix [#77249](https://github.com/vllm-project/vllm/pull/77249) is open |
| [vllm#57353](https://github.com/vllm-project/vllm/issues/57353) | [`kimi/k3-bug-truncated-reasoning-recorded`](../fixtures/kimi/imported.jsonl) | pass | Open. Fix [#57366](https://github.com/vllm-project/vllm/pull/57366) is open and has conflicts |
| [vllm#57688](https://github.com/vllm-project/vllm/issues/57688) | [`kimi/k3-bug-response-only-completion`](../fixtures/kimi/imported.jsonl) | pass | Open. Passes since 0.36.0 ([#65169](https://github.com/vllm-project/vllm/pull/65169)) |
| [vllm#57699](https://github.com/vllm-project/vllm/issues/57699) | [`qwen3-xml/bug-missing-close-parameter-before-function`](../fixtures/qwen3-xml/imported.jsonl) | fail | Open. Fixes [#57707](https://github.com/vllm-project/vllm/pull/57707) and [#59882](https://github.com/vllm-project/vllm/pull/59882) are open. Also [reported for Qwen4](https://github.com/vllm-project/vllm/issues/57699#issuecomment-8237638052) on v0.36.0 |
| [vllm#77892](https://github.com/vllm-project/vllm/issues/77892) | [`deepseek/sglang-v4-self-closing-invoke`](../fixtures/deepseek/engine-tests.jsonl) | fail | Open. The reporter took the input [from this fixture](outside-use.md). Fix [#77958](https://github.com/vllm-project/vllm/pull/77958) is open |
| [vllm#73537](https://github.com/vllm-project/vllm/issues/73537) | [`qwen3-xml/q38-marker-in-arguments`](../fixtures/qwen3-xml/rendered.jsonl) | fail (vLLM Rust) | Open. Fix [#73559](https://github.com/vllm-project/vllm/pull/73559) is open. We have not replayed it |
| [vllm#47643](https://github.com/vllm-project/vllm/pull/47643) (fix PR) | [`nemotron/v3-python-literals`](../fixtures/nemotron/v3-render.jsonl) | fail | Open. It reads `None` as null in the Python frontend. vLLM Rust already passes. We have not replayed it |
| [sglang#59180](https://github.com/sgl-project/sglang/pull/59180) (fix PR) | [`nemotron/v3-python-literals`](../fixtures/nemotron/v3-render.jsonl) | fail | Open. It reads `None` as null for nullable arguments. We have not replayed it |
| [sglang#25073](https://github.com/sgl-project/sglang/issues/25073) | [`gemma4/parallel-three-calls`](../fixtures/gemma4/parallel.jsonl) | pass | Closed by the inactivity bot. Fixed in 1.0.1 by [#51592](https://github.com/sgl-project/sglang/pull/51592) |
| [sglang#40739](https://github.com/sgl-project/sglang/issues/40739) | [`qwen3-xml/bug-coder-text-after-call`](../fixtures/qwen3-xml/imported.jsonl) | fail | Closed by the inactivity bot. Fix [#40778](https://github.com/sgl-project/sglang/pull/40778) is open |
| [ollama#18530](https://github.com/ollama/ollama/issues/18530) | [`qwen3-xml/bug-coder-missing-tool-call-opener`](../fixtures/qwen3-xml/imported.jsonl) | fail | Open. Fixes [#18532](https://github.com/ollama/ollama/pull/18532) (has conflicts), [#18538](https://github.com/ollama/ollama/pull/18538) and [#19764](https://github.com/ollama/ollama/pull/19764) are open |
| [ollama#20898](https://github.com/ollama/ollama/issues/20898) | [`gemma4/vllm-malformed-no-brace`](../fixtures/gemma4/malformed.jsonl) | fail | Open. The fixture passed at `7af39318`. [#20239](https://github.com/ollama/ollama/pull/20239), on `main` and not in v0.40.26, adds a grammar meant to prevent it |
| [ollama#16932](https://github.com/ollama/ollama/issues/16932) | [`deepseek/v31-nested-json`](../fixtures/deepseek/v31.jsonl) | fail | Open. The report is for devstral-small-2 and a parameter called `name`. Our fixture loses its call the same way, through a nested `name` key. Renaming that key brings the call back |
| [mlx-lm#1992](https://github.com/ml-explore/mlx-lm/issues/1992) | [`qwen3-xml/q38-marker-in-arguments`](../fixtures/qwen3-xml/rendered.jsonl) | fail (mlx-lm 0.32.2) | Open. Fixes [#1993](https://github.com/ml-explore/mlx-lm/pull/1993) and [#1996](https://github.com/ml-explore/mlx-lm/pull/1996) are open. We have not replayed them |

Added with the fixtures of 2027-01-01. "Our result" here is a local replay on macOS arm64 that day, at the pins in [`coverage-facts.json`](coverage-facts.json). The states were read the same day.

| Thread | Fixture | Our result | State on 2027-01-01 |
|---|---|---|---|
| [llama.cpp#30118](https://github.com/ggml-org/llama.cpp/issues/30118) | [`qwen3-xml/bug-q36-missing-tool-call-opener`](../fixtures/qwen3-xml/imported.jsonl) | fail | Open |
| [ollama#20578](https://github.com/ollama/ollama/issues/20578) | [`gemma4/bug-ollama-20578-doubled-string-delimiter`](../fixtures/gemma4/bug-reports.jsonl) | fail | Open. Fix [#20794](https://github.com/ollama/ollama/pull/20794) is open. We have not replayed it |
| [ollama#20898](https://github.com/ollama/ollama/issues/20898) | [`gemma4/bug-ollama-20898-command-as-name`](../fixtures/gemma4/bug-reports.jsonl) and `...-command-with-call-ending` | pass | Open. v0.40.26 returns an error, `7af39318` dropped the text silently, and the fixtures accept both. The likely cause is [#20046](https://github.com/ollama/ollama/pull/20046) (not bisected) |

## Before you file

1. Reproduce the bug on the engine's latest release. The findings below were made on older versions.
2. Search the engine's tracker for duplicates, closed issues included.
3. Follow the project's policy on AI-assisted reports. llama.cpp and transformers want bug reports written by a person. vLLM wants AI use disclosed. See [AGENTS.md](../AGENTS.md#rules-please-follow-them-they-protect-the-projects-credibility), rule 3.
4. Check the [known fidelity limits](DESIGN.md#known-fidelity-limits) for that engine.

Then add a row above. The `upstream` field in `triage.jsonl` lists only issues that other people filed, so it does not show our own reports.

## Unfiled findings

"Draft" is the id of the report we drafted for v0.1.0. The full drafts, with inputs, outputs and suggested titles, are in git at [`v0.4.0:RELEASE_CHECKLIST.md`](https://github.com/redd34/canitoolcall/blob/v0.4.0/RELEASE_CHECKLIST.md), section 7. Don't file a draft as written. Several have the wrong cause or are already reported, as noted here.

Every fixture below still fails in our newest published run.

### vLLM

| Finding | Fixture | Before filing | Draft |
|---|---|---|---|
| hermes: `</tool_call>` inside a JSON string argument loses the call | [`qwen3-hermes/marker-in-arguments`](../fixtures/qwen3-hermes/edge.jsonl) | Already reported as [vllm#45167](https://github.com/vllm-project/vllm/issues/45167) (open, marked stale). Fixes [#55848](https://github.com/vllm-project/vllm/pull/55848) and [#48353](https://github.com/vllm-project/vllm/pull/48353) (non-streaming only) are open, so a comment adds little. GLM, Qwen3-Coder and Gemma do not escape values, so for them this is partly a format ambiguity | V2 |
| gpt-oss: output cut inside a call header leaks the header into content | [`gpt-oss/harmony-truncated-in-header`](../fixtures/gpt-oss/rendered.jsonl) | The input is cut by `max_tokens`. Say so in the report | V6, second half |

### SGLang

| Finding | Fixture | Before filing | Draft |
|---|---|---|---|
| Text before a call is lost when both arrive in one delta (10 fixtures on 1.0.0, all still failing on 1.0.1) | [`deepseek/v3-text-before-call`](../fixtures/deepseek/v3.jsonl) | Belongs to [sglang#31915](https://github.com/sgl-project/sglang/issues/31915). Check whether open PR [#46389](https://github.com/sgl-project/sglang/pull/46389) covers it | S1, remainder |
| gpt-oss: commentary text without a recipient is dropped | [`gpt-oss/llamacpp-commentary-content-only`](../fixtures/gpt-oss/imported.jsonl) | [sglang#41315](https://github.com/sgl-project/sglang/issues/41315) does not mention it. Try open PR [#44780](https://github.com/sgl-project/sglang/pull/44780) first | S3, remainder |
| Marker text inside an argument breaks streaming | [`qwen3-hermes/marker-in-arguments`](../fixtures/qwen3-hermes/edge.jsonl) | Affects several detectors. Split JSON formats, which are unambiguous, from XML-style ones. Open PR [#54175](https://github.com/sgl-project/sglang/pull/54175) changes only the Hermes detector | S6 |
| Kimi K3: a call cut by `max_tokens` streams unfinished arguments (new in 1.0.0) | [`kimi/k3-truncated-inside-argument`](../fixtures/kimi/truncated.jsonl) | Looks intended upstream. First decide how our truncation policy treats streamed partial calls | S7 |

### llama.cpp

A person must write these. Our pin is from September 2026, so re-check on a current build.

| Finding | Fixture | Before filing | Draft |
|---|---|---|---|
| DeepSeek V3/V3.1 with the official Hugging Face template: the generated tool grammar contains the template analyser's placeholder text, such as `'AA_ARG_FST_AA': 'XXXX'`, and rejects a real call | [`deepseek/v3-single-call`](../fixtures/deepseek/v3.jsonl) | Rewrite the draft around the grammar and quote the rule. The draft describes only a parse error, which a live server may never reach. Confirm with a GGUF that embeds the official template | L1 |
| Kimi K3: `<\|end_of_msg\|>` leaks into content | [`kimi/k3-vllm-reasoning-prefix-consumed`](../fixtures/kimi/imported.jsonl) | Confirm on a live `llama-server` | L2 |
| A plain Llama 3 JSON answer raises an error instead of becoming content. So does a Kimi K3 call with escaped attribute keys | [`llama/l3-json-answer-not-a-call`](../fixtures/llama/l3-render.jsonl), [`kimi/k3-xtml-attr-escaping`](../fixtures/kimi/k3-render.jsonl) | File the two separately. Explain the difference from [#27720](https://github.com/ggml-org/llama.cpp/issues/27720), which was closed as not feasible | L3 |
| Llama 3: special-token text inside an argument is deleted | [`llama/l3-marker-in-arguments`](../fixtures/llama/l3-render.jsonl) | The replay encodes that text as special tokens. Show that a model does too | L4 |
| Mistral-Small-3.2 and Mistral-7B-v0.3 calls are rejected. **Do not file** | [`mistral/vllm-v11-single-call`](../fixtures/mistral/imported.jsonl), [`mistral/vllm-v3-parallel`](../fixtures/mistral/imported.jsonl) | The draft blames the BOS token, which is wrong. For Small-3.2 the trigger is the EOS token: with it, the generated grammar asks for `[ARGS]` twice. Calls in that form parsed correctly, so a live server probably returns correct calls. For 7B-v0.3 neither token matters, and its grammar wants a comma after the arguments. Test both on a live `llama-server` with real weights | L5 |

The DeepSeek (L1) and Mistral (L5) notes come from replays on 2026-12-22 with a modified copy of the harness and no model weights.

### Ollama

| Finding | Fixture | Before filing | Draft |
|---|---|---|---|
| gpt-oss: marker text inside an argument raises `error parsing tool call` | [`gpt-oss/harmony-marker-in-arguments`](../fixtures/gpt-oss/rendered.jsonl) | [ollama#17638](https://github.com/ollama/ollama/issues/17638) (open) reports the same error. Check whether the cause is the same. Leave out qwen3: Ollama's library builds of it do not use the built-in parser, and the one they use passes this case. Gemma 4 and GLM are already reported above | O2, remainder |
| Gemma 4: output cut off inside a second call fails the request with `expected '{' in tool call`. Without streaming, the complete first call is lost. New since `7af39318` | [`gemma4/vllm-two-calls-cut-after-second-name`](../fixtures/gemma4/derived-truncated.jsonl) | The likely cause is [#20046](https://github.com/ollama/ollama/pull/20046) (not bisected). Four short searches on 2027-01-01 found no report. Replay `main` first: its parser has changed since v0.40.26 | none |

### transformers

A person must write these.

| Finding | Fixture | Before filing | Draft |
|---|---|---|---|
| `parse_response` raises on valid Gemma 4 calls: tool names with `-` or `.`, keys with spaces, marker text in strings | [`gemma4/vllm-hyphenated-function-name`](../fixtures/gemma4/engine-tests.jsonl), [`gemma4/edge-values-key-with-space`](../fixtures/gemma4/edge.jsonl), [`gemma4/marker-in-arguments`](../fixtures/gemma4/edge.jsonl) | Names: already reported as [transformers#49422](https://github.com/huggingface/transformers/issues/49422), closed by a bot, with [#49423](https://github.com/huggingface/transformers/pull/49423) open but in conflict. Keys: [#51763](https://github.com/huggingface/transformers/pull/51763) was closed unmerged by its author on 2026-12-25, and we found no other open PR. A short search found no report for marker text | T1 |

### Findings from our own testing

Found in our own testing in December 2026. Don't open a new issue for either: a comment on the closest thread is enough. Searched on 2027-01-01.

| Finding | Fixture | Closest upstream threads |
|---|---|---|
| A `<tool_call>` mention in Qwen3 reasoning loses the real call on vLLM 0.35.0 and 0.36.0 with `hermes` ([#119](https://github.com/redd34/canitoolcall/issues/119)) | [`qwen3-hermes/bug-tool-call-mention-in-reasoning`](../fixtures/qwen3-hermes/bug-reports.jsonl) | [vllm#56658](https://github.com/vllm-project/vllm/issues/56658) describes the same lost output. [vllm#58147](https://github.com/vllm-project/vllm/issues/58147) is the same cause with `qwen3_coder`, and its fix [#59821](https://github.com/vllm-project/vllm/pull/59821) is open. [vllm#53638](https://github.com/vllm-project/vllm/pull/53638) (open) covers the extra `}` when streaming. For SGLang, [#60716](https://github.com/sgl-project/sglang/pull/60716) and [#42030](https://github.com/sgl-project/sglang/pull/42030) (has conflicts) are open |
| A Hermes call missing its last brace parses differently per token grouping ([#117](https://github.com/redd34/canitoolcall/issues/117)) | [`qwen3-hermes/bug-missing-outer-brace`](../fixtures/qwen3-hermes/bug-reports.jsonl) | SGLang `qwen`: [#47986](https://github.com/sgl-project/sglang/pull/47986) (open, has conflicts) says it rejects complete calls with invalid JSON, which should include this one. We have not replayed it. [sglang#60840](https://github.com/sgl-project/sglang/issues/60840) and [#54175](https://github.com/sgl-project/sglang/pull/54175) are about the `hermes` parser. vLLM: no exact match found. [vllm#63358](https://github.com/vllm-project/vllm/issues/63358) and [vllm#63309](https://github.com/vllm-project/vllm/issues/63309) are related, and their fixes [#63375](https://github.com/vllm-project/vllm/pull/63375) and [#63327](https://github.com/vllm-project/vllm/pull/63327) are open |

### Findings without a draft

These are classed as engine bugs in the [November triage](../results/2026-11-15/triage.jsonl), which has a summary and a repro command for each. We have no record of an upstream search for them.

| Finding | Fixture |
|---|---|
| `vllm-deepseek-v3-malformed-call-fragments` | [`deepseek/vllm-v3-malformed-missing-brace`](../fixtures/deepseek/malformed.jsonl) |
| `vllm-truncated-drops-complete-call` | [`qwen3-hermes/vllm-two-calls-no-separator-cut-after-second-open`](../fixtures/qwen3-hermes/derived-truncated.jsonl) |
| `sglang-missing-close-corrupts-argument` | [`glm/glm47-missing-last-close-arg-value`](../fixtures/glm/truncated-malformed.jsonl) |
| `sglang-pythonic-underscore-identifier` | [`llama/l4-bug-leading-underscore-identifier`](../fixtures/llama/imported.jsonl) |
| `sglang-kimi-k2-text-after-section` | [`kimi/k2i-vllm-content-after-tool-section`](../fixtures/kimi/imported.jsonl) |
| `sglang-qwen3-coder-bare-function` | [`qwen3-xml/llamacpp-coder-bare-function`](../fixtures/qwen3-xml/imported.jsonl) |
| `sglang-mistral-think-text-not-separated` | [`mistral/vllm-v11-think-text`](../fixtures/mistral/imported.jsonl) |
| `sglang-truncated-drops-complete-call` | [`llama/l4-truncated-missing-close-bracket`](../fixtures/llama/recorded.jsonl) |
| `sglang-truncated-tail-as-content` | [`mistral/vllm-v11-parallel-cut-after-second-args`](../fixtures/mistral/derived-truncated.jsonl) |
| `llamacpp-missing-close-corrupts-argument` | [`glm/glm47-missing-last-close-arg-value`](../fixtures/glm/truncated-malformed.jsonl) |
| `llamacpp-truncated-drops-complete-call` | [`qwen3-hermes/vllm-two-calls-no-separator-cut-after-second-open`](../fixtures/qwen3-hermes/derived-truncated.jsonl) |
| `ollama-missing-close-rejected` | [`qwen3-xml/bug-missing-close-parameter-before-function`](../fixtures/qwen3-xml/imported.jsonl) |
| `ollama-malformed-json-raises` (at `7af39318` only: the library model's parser passes it) | [`qwen3-hermes/sglang-malformed-json-in-tags`](../fixtures/qwen3-hermes/malformed.jsonl) |
| `transformers-gemma4-malformed-call-raises` | [`gemma4/vllm-malformed-no-brace`](../fixtures/gemma4/malformed.jsonl) |
| `transformers-gemma4-content-overwritten` | [`gemma4/sglang-text-around-call`](../fixtures/gemma4/engine-tests.jsonl) |
| `transformers-truncated-drops-complete-call` | [`gemma4/vllm-two-calls-cut-after-second-name`](../fixtures/gemma4/derived-truncated.jsonl) |

### Drafts already reported

For maintainers who read the old drafts: V1 is vllm#48020, V3 and V4 are vllm#58824, V5 is vllm#47906, the first half of V6 is vllm#58825, and V7 is vllm#56263. S2 is sglang#35083, S3 is sglang#41315, S4 is sglang#41316 and S5 is sglang#41317. O1 is ollama#18658. O2 is split over ollama#18659 (GLM), #16075 (Gemma 4) and #18340 (qwen3).
