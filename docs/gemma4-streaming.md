# When three Gemma 4 tool calls become one on SGLang 1.0.0

For [`gemma4/parallel-three-calls`](https://github.com/redd34/canitoolcall/blob/8ed1daf49eaec1e1c4510fda0f6f0e2a9b382a82/fixtures/gemma4/parallel.jsonl#L2), the non-streaming parser returned three weather calls in order. All eight streaming strategies reconstructed **one call** with an unknown function name and invalid JSON arguments.

The committed [December 17, 2026 snapshot](../results/2026-12-17/README.md) records this case ([CI run 50025822345](https://github.com/redd34/canitoolcall/actions/runs/50025822345), Linux x86_64). A replay on macOS arm64 gave the same parser configuration, output and checks. Both used SGLang 1.0.0 with the `gemma4` tool and reasoning parsers, thinking disabled, `tool_choice=auto` and `skip_special_tokens=false`. **SGLang 1.0.1 (PyPI, 2026-12-19) fixes this case** ([#51592](https://github.com/sgl-project/sglang/pull/51592)): its Gemma 4 detector sends the position of the call instead. All eight streaming strategies then return the three calls. If you see this symptom, upgrade.

This is an offline replay of one fixed input. It does not show what a model would generate or what a live server would send. For other symptoms, start at [troubleshooting](troubleshooting.md).

## What the parser received

The [fixture generator](../scripts/fixtures/gemma4/build.py) rendered an assistant turn with the [official Gemma 4 31B IT template](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/chat_template.jinja). Replay used the stored token IDs and the tokenizer at the same revision. The [Gemma format](formats/gemma4.md) puts adjacent calls on one line. This is the exact `raw_output`:

```text
<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|><|tool_call>call:get_weather{city:<|"|>London<|"|>}<tool_call|><|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>,unit:<|"|>c<|"|>}<tool_call|>
```

## What the client reconstructed

Without streaming, the parser returned the expected calls:

```json
[
  {"name": "get_weather", "arguments_raw": "{\"city\": \"Paris\"}"},
  {"name": "get_weather", "arguments_raw": "{\"city\": \"London\"}"},
  {"name": "get_weather", "arguments_raw": "{\"city\": \"Tokyo\", \"unit\": \"c\"}"}
]
```

With one token per step, it returned a single entry:

```json
[
  {"name": "get_weatherget_weatherget_weather", "arguments_raw": "{\"city\": \"Paris\"}{\"city\": \"London\"}{\"city\": \"Tokyo\", \"unit\": \"c\"}"}
]
```

The other seven strategies (`one`, `special`, and `rand:1:8` through `rand:5:8`) gave the same entry. So `split_invariance` **passed** while `stream_equals_nonstream` **failed**: every split agreed on the wrong result. The three adjacent JSON objects also failed `arguments_json`, because a client cannot decode them as one object.

## Reproduce one case

From a checkout of [the tested revision](https://github.com/redd34/canitoolcall/tree/8ed1daf49eaec1e1c4510fda0f6f0e2a9b382a82), use Bash and uv. Setup needs network access for dependencies and the pinned tokenizer, configuration and template files. It downloads no model weights.

```sh
uv sync --frozen
bash scripts/engines/sglang.sh
.venvs/sglang/bin/python - <<'PYTHON'
from scripts.engines.prefetch_hf import ALLOW, fetch
fetch("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", ALLOW)
PYTHON
```

Run the replay offline. The separate output directory keeps this report out of a full matrix build.

```sh
uv run --offline --frozen canitoolcall run --engine sglang \
  --id gemma4/parallel-three-calls --env HF_HUB_OFFLINE=1 \
  --observed all --out results/gemma4-parallel
```

That revision pins SGLang 1.0.0, so expect exit code `1` with one failed case and zero errors. The current checkout pins 1.0.1, where the case passes. Then print the calls from the saved report.

```sh
uv run --offline --frozen python - <<'PYTHON'
import json
from pathlib import Path

report = json.loads(Path("results/gemma4-parallel/sglang-1.0.0.json").read_text())
case, = report["cases"]
print(case["fixture_id"], report["summary"]["totals"])
observed = case["observed"]
for mode, result in {"nonstream": observed["nonstream"], **observed["streams"]}.items():
    print(mode, result["tool_calls"])
PYTHON
```

## Where the calls merged

The calls already shared an index when SGLang emitted them. A follow-up replay on December 17 used the `token` strategy and printed each `choices[].delta.tool_calls[]` entry before [the adapter accumulates it](../src/canitoolcall/adapters/sglang.py) (`StreamAccumulator.add_sse`). Call IDs are shortened here.

```text
index 0  id call_128a…  name get_weather
index 0  id null        arguments {"city": "Paris"}
index 0  id call_5667…  name get_weather
index 0  id null        arguments {"city": "London"}
index 0  id call_69c8…  name get_weather
index 0  id null        arguments {"city": "Tokyo", "unit": "c"}
```

Each call has its own ID, but all three use `index: 0`. In SGLang 1.0.0 the [Gemma 4 detector](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/function_call/gemma4_detector.py#L380) looks up `tool_index` by function name, which gives the function's position in the request's `tools` list. The [serving code](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/openai/serving_chat.py#L3818) sends that value as the delta `index`, where a client expects the position of the call in the response. Replaying the same output with another tool listed first moved all three calls to `index: 1`, as this explanation predicts.

A client that joins fragments by index, like our [accumulator](../src/canitoolcall/results.py) (`StreamAccumulator`), therefore merges repeated calls to the same function. This has not been checked against a live server.

## Checking another case

Print the raw `choices[].delta.tool_calls[]` events before your client merges them. Track each call's `index`, `id`, name and argument fragments. If different calls share or omit an index, look at the engine's detector and serving code. If every call has its own index, look at the client's merge logic.
