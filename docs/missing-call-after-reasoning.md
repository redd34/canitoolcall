# When reasoning arrives but the tool call is missing

A client receives reasoning but an empty `tool_calls` list. This example is from SGLang 1.0.0 and gpt-oss. For other symptoms, start at [troubleshooting](troubleshooting.md).

## What broke in this case

[`gpt-oss/harmony-multiline-reasoning`](https://github.com/redd34/canitoolcall/blob/8ed1daf49eaec1e1c4510fda0f6f0e2a9b382a82/fixtures/gpt-oss/rendered.jsonl#L17) is a [history render](../scripts/fixtures/gpt-oss/render_gpt_oss.py) made with `openai-harmony` 0.0.8. After the analysis message ends, the [Harmony header](formats/gpt-oss.md#format) places the recipient `to=functions.search` before the commentary channel. This is the tail of the stored text, starting at the end of analysis.

```text
<|end|><|start|>assistant to=functions.search<|channel|>commentary <|constrain|>json<|message|>{"query": "weather Paris"}
```

**Why the call went missing.** SGLang 1.0.0's gpt-oss detector does not recognise a recipient in the role header. The [November triage](../results/2026-11-15/triage.jsonl) recorded the same gap on SGLang 0.5.20 as `sglang-gpt-oss-role-header-recipient`. We reported it in [sglang#41315](https://github.com/sgl-project/sglang/issues/41315), which the inactivity bot closed. [SGLang PR #44780](https://github.com/sgl-project/sglang/pull/44780), open on 2026-12-22, proposes support for this header form.

Harmony permits both positions. History renderers put the recipient next to `assistant`, as shown above. Models normally generate it after the channel, in the form SGLang parses.

The control fixture [`gpt-oss/harmony-spec-receiving-tool-calls`](../fixtures/gpt-oss/imported.jsonl#L20) passed in the same run. It also has reasoning followed by a call, but its call header starts with `<|start|>assistant<|channel|>commentary to=functions.get_weather`. So SGLang does not lose every call after reasoning. The position of `to=` decides.

SGLang 1.0.0 used `gpt-oss` for both tool and reasoning parsing, the `openai/gpt-oss-20b` tokenizer at `6cee5e8`, reasoning enabled, `tool_choice=auto` and `skip_special_tokens=false`. The adapter appended the `<|call|>` stop token, which the engine kept.

| Result | Reasoning | Tool calls | Assistant content |
|---|---|---|---|
| Expected | Three lines of reasoning with a blank line before the last step | One `search` with `{"query": "weather Paris"}` | None |
| Non-streaming | Matched | Empty | Raw tool message from `<\|start\|>` through `<\|call\|>` |
| All eight streaming strategies | Matched | Empty | None |

`expected_match` failed in both modes. Only the non-streaming result failed `no_leakage`. The `stream_equals_nonstream` failure points to the content difference, even though both modes lost the same call.

The committed [December 17, 2026 snapshot](../results/2026-12-17/README.md) records this case ([CI run 50025822345](https://github.com/redd34/canitoolcall/actions/runs/50025822345), Linux x86_64). An offline replay on macOS arm64 gave the same parser configuration, output and checks. SGLang 1.0.1 gave the same output on 2026-12-27. This covers one rendered input with the 20B configuration. It does not show the 120B model's behavior, or how often a live server receives this header.

## Reproduce the case

From [the replay checkout](https://github.com/redd34/canitoolcall/tree/03908786fc791c57629359d7e71419effc4d9d70), run these setup commands in Bash with uv. Setup uses the network for dependencies and tokenizer assets. It downloads no model weights.

```sh
uv sync --frozen
bash scripts/engines/sglang.sh
.venvs/sglang/bin/python - <<'PYTHON'
from scripts.engines.prefetch_hf import ALLOW, fetch
fetch("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", ALLOW)
PYTHON
```

Replay this one fixture offline. Expect exit code `1` with one failure and zero errors.

```sh
uv run --offline --frozen canitoolcall run --engine sglang \
  --id gpt-oss/harmony-multiline-reasoning --env HF_HUB_OFFLINE=1 \
  --observed all --out results/harmony-search
```

Then print the result from the saved report.

```sh
uv run --offline --frozen python - <<'PYTHON'
import json
from pathlib import Path

report = json.loads(Path("results/harmony-search/sglang-1.0.0.json").read_text())
case, = report["cases"]
print(case["fixture_id"], report["summary"]["totals"])
observed = case["observed"]
for mode, result in {"nonstream": observed["nonstream"], **observed["streams"]}.items():
    print(mode, bool(result["reasoning_content"]), result["tool_calls"], repr(result["content"]))
PYTHON
```

## Check another failure

1. Check the original model output for an actual tool message after the reasoning. Mentioning a tool inside reasoning does not request a call.
2. Find the next message's recipient, channel and stop token. Check which header form it uses.
3. Compare `reasoning_content`, `content` and `tool_calls` separately. A complete reasoning field and a clean content field can coexist with a lost call.
4. Check the wire events for structured tool deltas. If they are present, inspect how the client combines them. If they are absent, compare the parser configuration and original output with the fixture. Never execute a call inferred from free text.
