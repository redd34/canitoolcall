# Outside use

Public places where someone used a fixture, a check or a finding from this project outside this repository. Update it by hand, with a date. A star, a download or a clone is not a use.

**Last checked: 2027-01-01**, with GitHub issue, PR and code search for `canitoolcall`. That search misses private use and anything that does not name the project. Left out: public repositories where a contributor keeps replays made for this project or lists their own work on it, and pages that only list or mention the project.

| Date | Where | What was used | Who |
|---|---|---|---|
| 2026-12-25 | [vllm#77892](https://github.com/vllm-project/vllm/issues/77892), open. Fix [#77958](https://github.com/vllm-project/vllm/pull/77958) is open | The bug report takes its exact input from the fixture `deepseek/sglang-v4-self-closing-invoke` and names it | Independent. We found no earlier contact with this project |
| 2026-12-22 | [xorbitsai/inference#6554](https://github.com/xorbitsai/inference/pull/6554), merged | The PR replays the Qwen, GLM-5, MiniMax and Seed-OSS fixtures through Xinference's own parsers. Four more give the expected arguments | By a contributor to this project |
| 2026-12-21 | [earliest-emission](https://github.com/Ilakiancs/earliest-emission), a study of streaming tool-call parsers | Uses the corpus, pinned at `6e43d2b`, as reference fixtures in its evaluation. Its README says the paper is under submission | Independent. We found no earlier contact with this project |
| 2026-12-20 | [ollama#18663](https://github.com/ollama/ollama/pull/18663), open | The author changed the fix after we reported a regression found with `glm/glm47-missing-last-close-arg-value` | Prompted by us |
| 2026-10-26 | [glm-readiness-kit](https://github.com/Nainish-Rai/glm-readiness-kit), a conformance kit for GLM endpoints | Two test cases and a planted defect, all about unique call ids, name this project as a source. A third case, on exact string arguments, cites our reports [ollama#18659](https://github.com/ollama/ollama/issues/18659) and [ollama#18658](https://github.com/ollama/ollama/issues/18658). We found no sign that it imports our fixtures | Independent. We found no earlier contact with this project |

## Reported bugs that a release fixed

| Report | Fixed in | Checked |
|---|---|---|
| [sglang#41316](https://github.com/sgl-project/sglang/issues/41316) | SGLang 1.0.1, by [#48034](https://github.com/sgl-project/sglang/pull/48034) | Replayed 2026-12-27 |
| [sglang#41317](https://github.com/sgl-project/sglang/issues/41317) | SGLang 1.0.1, by [#53065](https://github.com/sgl-project/sglang/pull/53065) | Replayed 2026-12-27 |

Both PRs name our issue, but not this project. The state of every report is in [Upstream reports](upstream-reports.md).

No pilot with an engine project has started.
