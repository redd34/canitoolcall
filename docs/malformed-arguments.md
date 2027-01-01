# When streamed tool arguments end inside a JSON string

A client receives one `write_file` call, but its arguments still end inside a string after the last streaming event. This example is from SGLang 1.0.0 and Kimi K2.6. For other symptoms, start at [troubleshooting](troubleshooting.md).

## What broke in this case

In [`kimi/k26-marker-terminator-in-string`](https://github.com/redd34/canitoolcall/blob/8ed1daf49eaec1e1c4510fda0f6f0e2a9b382a82/fixtures/kimi/k26-render.jsonl#L11), the [Kimi template](https://huggingface.co/moonshotai/Kimi-K2.6/blob/7eb5002f6aadc958aed6a9177b7ed26bb94011bb/chat_template.jinja) rendered a literal `<|tool_call_end|>` inside the requested file contents. A second occurrence closes the call. The [format guide](formats/kimi.md) describes the delimiters.

SGLang 1.0.0 used `kimi_k2` for both tool and reasoning parsing, `moonshotai/Kimi-K2.6` tokenizer revision `7eb5002`, thinking enabled, `tool_choice=auto` and `skip_special_tokens=false`. The non-streaming parser returned the expected arguments and passed `arguments_json`.

```json
{"path": "end.txt", "content": "stop at <|tool_call_end|> please"}
```

All eight streaming strategies produced the same incomplete result. Here are the two fields as Python strings so that spaces at the boundary are visible.

```text
tool_calls[0].arguments_raw = '{"path": "end.txt", "content": "stop at '
content = ' please"}'
```

The literal marker disappeared, and the text after it moved into `content`. The streamed `arguments_json` check failed with an unterminated string. `no_leakage` passed, so that check alone would have missed the damage.

The committed [December 17, 2026 snapshot](../results/2026-12-17/README.md) records this case ([CI run 50025822345](https://github.com/redd34/canitoolcall/actions/runs/50025822345), Linux x86_64). An offline replay on macOS arm64 gave the same parser configuration, output and checks. SGLang 1.0.1 gave the same output on 2026-12-27. This shows where the parser cut this input. It does not show how often a live model generates the pattern.

**Likely cause from source inspection.** In SGLang 1.0.0, `KimiK2Detector.parse_streaming_increment` [finds the first `<|tool_call_end|>`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/function_call/kimik2_detector.py#L267-L270) and [cuts the argument text at that position](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/function_call/kimik2_detector.py#L315-L321), even when the marker occurs inside a JSON string. The [non-streaming regular expression](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/function_call/kimik2_detector.py#L71-L74) requires a closing `}` before the marker, so only the second occurrence matches here. We did not isolate these code paths in a separate test.

## Reproduce the case

From [the replay checkout](https://github.com/redd34/canitoolcall/tree/03908786fc791c57629359d7e71419effc4d9d70), run these setup commands in Bash with uv. Setup uses the network for dependencies and tokenizer assets. It downloads no model weights. This tokenizer loads Python code from a reviewed Kimi revision (`REMOTE_CODE_ALLOWLIST` in [base.py](../src/canitoolcall/adapters/base.py)).

```sh
uv sync --frozen
bash scripts/engines/sglang.sh
.venvs/sglang/bin/python - <<'PYTHON'
from scripts.engines.prefetch_hf import ALLOW, fetch
fetch("moonshotai/Kimi-K2.6", "7eb5002f6aadc958aed6a9177b7ed26bb94011bb", ALLOW)
PYTHON
```

Replay this one fixture offline. Expect exit code `1` with one failure and zero errors.

```sh
uv run --offline --frozen canitoolcall run --engine sglang \
  --id kimi/k26-marker-terminator-in-string --env HF_HUB_OFFLINE=1 \
  --observed all --out results/kimi-arguments
```

Then print the arguments from the saved report.

```sh
uv run --offline --frozen python - <<'PYTHON'
import json
from pathlib import Path

report = json.loads(Path("results/kimi-arguments/sglang-1.0.0.json").read_text())
case, = report["cases"]
print(case["fixture_id"], report["summary"]["totals"])
observed = case["observed"]
for mode, result in {"nonstream": observed["nonstream"], **observed["streams"]}.items():
    print(mode, repr(result["tool_calls"][0]["arguments_raw"]), repr(result["content"]))
PYTHON
```

## Check another failure

1. Check whether a non-streaming parse of the **same input** also fails. Two fresh requests to a live model can generate different text.
2. Wait for the stream to finish. Reassemble argument fragments by call index and keep assistant content separate.
3. Compare the final argument text with the original output, if available. Look for a literal delimiter at the split and check whether the missing suffix moved into content.
4. If the stored input itself ends early, check the finish reason and token limit. If it is complete, compare the engine's emitted fragments with the client's reconstruction. Reject an incomplete call before executing any tool.
