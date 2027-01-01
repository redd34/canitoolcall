# Is it the parser or the model?

`canitoolcall replay` takes one reply from your server and runs its raw text through the engine's own parser again, without and with streaming. Then it says what the capture can prove about the cause.

It works for **vLLM and SGLang**, at the versions this project pins. It needs a checkout and that engine's [parser environment](../CONTRIBUTING.md#development-setup), but no GPU and no model weights.

```sh
uv sync && bash scripts/engines/sglang.sh
uv run canitoolcall replay --engine sglang --model Qwen/Qwen3-0.6B \
  --request request.json --response response.json
```

Your request and reply stay on your machine. The first run for a model may download its tokenizer files from Hugging Face. The output contains the captured text, so treat it as private.

## Capture a reply

Repeat the failing request with `"return_token_ids": true` and save both sides:

```sh
curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' -d @request.json > response.json
```

- **vLLM:** works with and without streaming. For a stream, save the `data:` lines as they arrive (`curl -sN`).
- **SGLang:** works without streaming only. It rejects the option on a stream.
- **No token IDs?** vLLM leaves them out when the request sets `include_reasoning` to false. Otherwise, pass the raw model text, special tokens included, with `--text raw.txt`. You can add `--response` to compare it with what your server returned. Most Mistral models need token IDs, because their control tokens cannot be recovered from text.

The same request can produce different text the second time. Check that the saved reply still shows the problem.

## Example

Here the model left out a closing brace. This is real SGLang 1.0.0 output for a text we wrote by hand:

```text
sglang 1.0.0  Qwen/Qwen3-0.6B
parsers: tool qwen, reasoning qwen3

conclusion: the model, and the parser does not handle it cleanly
  - a call's JSON is broken: Expecting ',' delimiter at ': {"city": "Paris"}\n</tool_call>'
  - streaming (token by token, random groups 1/2/3/4/5) and non-streaming disagree: content (whitespace only): without streaming None, got '\n\n'; tool_calls: without streaming [], got ['get_weather']

raw model output
  | <think>
  | The user wants the weather in Paris.
  | </think>
  | 
  | <tool_call>
  | {"name": "get_weather", "arguments": {"city": "Paris"}
  | </tool_call>

without streaming
  call       (none)
  content    (none)
  reasoning  "\nThe user wants the weather in Paris.\n"

streaming (all at once, split at special tokens)
  call       (none)
  content    (none)
  reasoning  "\nThe user wants the weather in Paris.\n"

streaming (token by token, random groups 2/4/5)
  call       get_weather {"city": "Paris"}
  content    "\n\n"
  reasoning  "\nThe user wants the weather in Paris.\n"

streaming (random groups 1)
  call       get_weather {"city": ""}
  content    "\n\n"
  reasoning  "\nThe user wants the weather in Paris.\n"

streaming (random groups 3)
  call       get_weather 
  content    (none)
  reasoning  "\nThe user wants the weather in Paris.\n"
```

The model made the mistake. SGLang then dropped the call and its text without streaming. When streaming, the result depended on how the tokens were grouped: a repaired call, an empty city, empty arguments or no call. "Random groups" are repeatable splits of 1 to 8 tokens, because a busy server can send several tokens at once.

## What it concludes

| Conclusion | Why | Exit code |
|---|---|---:|
| no problem found on this text | Both modes agree and the parse is clean. If your server's reply was given, it matches | 0 |
| the parser | The parser raised an error, or gave different results with and without streaming | 1 |
| the model | A call's JSON is broken in the raw text, or the model called a tool you did not offer | 1 |
| the model, and the parser … | Both of the above, or a Hermes call has no `"arguments"` and the parser then failed or gave different results | 1 |
| not this parser version | The parse is clean, but your server returned something else. Compare versions, parser flags and the chat template | 1 |
| the reply is cut off | It hit its token limit, the server stopped it early (a finish reason such as `abort`, `error`, `timeout` or `content_filter`), or the capture is incomplete. Fix that before you look further | 1 |
| can't tell | Something looks wrong, but the capture does not show whose fault it is | 1 |

Exit code 2 means the capture could not be replayed. `--json` prints the full report.

## How far to trust it

There is no expected answer to compare with, so it can miss problems. We ran every fixture it can replay through it without showing it the expected parse. These are the well-formed ones that were not cut off (vLLM on 2026-12-22, SGLang on 2026-12-27, macOS arm64). `scripts/replay_calibration.py` reproduces the counts:

| | vLLM 0.35.0 | SGLang 1.0.1 |
|---|---:|---:|
| **Correct parses** | 409 | 360 |
| no problem found | 399 | 351 |
| can't tell | 10 | 9 |
| blamed on the parser or the model | 0 | 0 |
| **Wrong parses** | 66 | 91 |
| the parser | 45 | 79 |
| can't tell | 9 | 11 |
| no problem found | 12 | 1 |

- **"No problem found" does not prove the values are right.** Both modes can agree on the same wrong value. Read the call next to the raw text.
- **Broken JSON is only checked in formats that write arguments as JSON:** Hermes-style Qwen3, Kimi K2, DeepSeek V3 and V3.1, Mistral, Llama 3 after `<|python_tag|>`, and gpt-oss.
- **On live servers we have tried one small model.** See [below](#on-live-servers). Other models were only tested offline.
- **A server set to the wrong tool parser can also change what the model writes.** One vLLM reply then held a malformed call, and the conclusion was "the model, and the parser", not "not this parser version". Check your parser flags first.
- **Your prompt is not replayed.** A short placeholder conversation stands in for it, with your tools and thinking setting. Other request fields that can change a parse are listed under `notes`, and a different server reply then counts as "can't tell".
- **Only `tool_choice: "auto"` works.** Forced calls take another path through the server.

### On live servers

On 2026-12-23 we ran `Qwen/Qwen3-0.6B` on real vLLM 0.35.0 (CPU, Linux arm64) and SGLang 1.0.0 (Metal, macOS) servers and replayed their replies with `scripts/replay_live.py`:

| | vLLM 0.35.0 | SGLang 1.0.0 |
|---|---:|---:|
| Replies captured | 52 | 19 |
| No token IDs, so refused | 2 | 0 |
| Replay gives what the server returned | 50 of 50 | 19 of 19 |

- **What they cover:** single and parallel calls, nested and Unicode arguments, thinking on and off, replies cut by `max_tokens`, and `parallel_tool_calls: false`. vLLM was tried with and without streaming, with up to 4 tokens per chunk.
- **Forced texts:** on vLLM, constrained decoding made the model write seven fixed texts, each with and without streaming. Four are failures: two broken calls, an unknown tool and a call in the wrong format. Three are not: a valid call, a valid call with markup in an argument, and an example in prose. All 14 replies got a conclusion we had listed as acceptable. For the call with markup in an argument, that was anything that does not blame the model.
- **Failures on SGLang:** in a separate run, we got three broken calls by banning closing braces and one unknown tool by prompting. All four got the right conclusion. The script does not repeat this run.
- **Wrong parser flag:** with the Llama 3 tool parser set on purpose, also in separate runs, valid calls the model wrote on its own were reported as "not this parser version" on both engines.
- **A real parser failure:** in one vLLM reply the model mentioned `<tool_call>` while reasoning and then made two valid calls. Without streaming, vLLM returned no call and put part of the reasoning in the answer. Replay blamed the parser.

## Models and versions

- **Listed models with a pinned tokenizer** need nothing else. If your server uses another name for the model, pass its Hugging Face ID with `--model`.
- **Other models** also need `--revision` (the tokenizer commit your server uses), and `--family` if we do not list the model at all.
- **Your engine version may differ from ours.** With vLLM the version is usually in the reply, and you get a note if it differs. For SGLang, pass `--server-version`.
