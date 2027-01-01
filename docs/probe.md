# Probe a running server

`canitoolcall probe` sends scripted tool-use requests to an OpenAI-compatible server, without and with streaming, and reports pass or fail for each one.

```sh
uvx canitoolcall probe --base-url http://localhost:11434/v1 --model qwen3:8b
```

`--base-url` is the API root, usually ending in `/v1`. The example assumes a local Ollama that serves `qwen3:8b`. For OpenRouter, Groq, Together, Fireworks and DeepInfra, see [hosted providers](probing-providers.md).

A probe tests the model, chat template, server settings and parser together. A failure does not tell you which one is at fault, and a second run can give another result. To check a parser alone, use the [recorded offline results](../README.md#reading-a-lookup). To work from a symptom, use [troubleshooting](troubleshooting.md).

## How many requests it sends

| Options | Requests |
|---|---:|
| default | 22 |
| `--no-stream` | 11 |
| `--api both` | 44 |
| `--api both --no-stream` | 22 |

There are 10 scenarios. `call-id-roundtrip` sends a second request in each mode, but only if its first reply passes. Every request uses `temperature: 0` and sets no `max_tokens`.

A server on this machine (`localhost`, a loopback address or `0.0.0.0`) gets one request at a time, because many local servers handle only one. Other servers get 4 at once. `--concurrency N` overrides both. Raise it for a local vLLM or SGLang to finish sooner. Lower it to 1 for a server elsewhere on your network that handles one request at a time. Otherwise, waiting requests can time out and show `error`.

`--timeout` (default 60) is how many seconds the probe waits for data. A reply without streaming usually arrives in one piece, so it must be ready within that time. A whole reply may take twice as long, 120 seconds by default, and then shows `error`. This also stops a model that repeats itself without end. Use `--timeout 300` for a slow server. The total is checked when data arrives, so a server that goes silent can add one more `--timeout`. Response headers and HTTP error bodies that arrive slowly are not covered.

## Scenarios

| Scenario | What must come back |
|---|---|
| `single-call` | one weather call for Paris |
| `parallel-calls` | two weather calls in one turn, Paris and Tokyo, in either order |
| `no-call` | a plain answer and no call, although a tool is offered |
| `nested-args` | one call with an array of objects and a nested object |
| `unicode-args` | one call whose arguments still contain `東京` and `🚀` |
| `empty-args` | one call to a tool without parameters, with a JSON object such as `{}` as arguments, not an empty string |
| `forced-tool-choice` | a call to the function named in `tool_choice`, with the city Lisbon |
| `tool-result-followup` | an answer in content after a scripted tool result, without another call |
| `call-id-roundtrip` | two calls with distinct IDs, then an answer once scripted results go back under those IDs |
| `reasoning-then-call` | one call, with any reasoning kept out of the content |

The probe never runs a tool that the model asks for.

## Example output

This output comes from the repository's **mock server**, not from a real engine. The mock was told to leave out the tool-call `index` in one streamed scenario, so that a failure shows.

```text
canitoolcall probe  http://127.0.0.1:8011/v1  model=mock-model

scenario              non-stream  stream  structural match
--------------------  ----------  ------  ----------------
single-call           pass        pass    pass
parallel-calls        pass        fail    pass
no-call               pass        pass    pass
nested-args           pass        pass    pass
unicode-args          pass        pass    pass
empty-args            pass        pass    pass
forced-tool-choice    pass        pass    pass
tool-result-followup  pass        pass    pass
call-id-roundtrip     pass        pass    pass
reasoning-then-call   pass        pass    pass

summary: 29 pass, 1 fail, 0 error, 0 skip

problems:
  parallel-calls [stream] fail: tool-call delta without an integer 'index' (clients cannot merge deltas)
```

To reproduce it from a checkout, after `uv sync`, start the mock in one terminal and run the probe in another:

```sh
uv run python scripts/probe_mock_server.py --port 8011 --omit-index parallel-calls
uv run canitoolcall probe --base-url http://127.0.0.1:8011/v1 --model mock-model
```

## How it judges

| Status | Meaning |
|---|---|
| `pass` | every check held |
| `pass*` | passed with a warning, listed under the table. Warnings do not change the exit code |
| `fail` | a reply arrived and broke a check, or a field in it had the wrong JSON type |
| `error` | no usable reply, for example HTTP 503, a timeout or a body that is not JSON |
| `skip` | the structural match had nothing to compare, because one of the replies could not be read |

Every reply is checked for these points:

- **Calls:** the exact number of calls, to tools that were offered.
- **Field types:** JSON types as in the OpenAI API. For example, `content` must be a string or `null`, and IDs and function names must be strings. The message names the field. A list of content parts in a reply fails too.
- **Arguments:** a JSON object that is valid against the tool's schema. Arguments the scenario needs, such as the event's title, must be there. Neither they nor any other argument that the schema declares may be empty.
- **Complete reply:** the model finished it. These fail:
  - a chat `finish_reason` of `length`, `max_tokens`, `model_length`, `abort`, `cancelled`, `content_filter`, `error`, `repetition`, `server_interrupted` or `timeout`
  - a Responses status of `incomplete`, `failed`, `cancelled`, `in_progress` or `queued`
  - a stream that just stops

  The probe sets no token limit itself, so after `length`, check the server's output and context limits. A missing or unknown `finish_reason` or status is a warning.
- **Weather cities:** the requested cities. Case and surrounding spaces do not matter. `París`, `東京` and `Lisboa` are accepted, and so is the matching country, as in `Paris, FR` or `Tokyo (Japan)`.
- **Markers:** no format markers, such as `<tool_call>`, `</arg_value>` or `<|im_start|>`, in content, tool names or arguments.
- **Text decoding:** no U+FFFD replacement character, which means broken UTF-8.
- **Reasoning:** delimiters such as `<think>` in `reasoning_content` fail. Tool-call markers there are only a warning, because models often draft a call while thinking. The probe also reads reasoning from a field named `reasoning`.

If a city is wrong, the message quotes the value. With an API key set, or for long values, it only says how many matched.

### Call IDs

`tool-result-followup` replays a fixed conversation with a fixed ID. `call-id-roundtrip` uses the IDs your server returned (`id` in chat, `call_id` in the Responses API). Missing or repeated IDs fail the scenario, and the second request is not sent. If the server rejects the second request, for example with HTTP 400 for an unknown `tool_call_id`, the row is an `error`.

### Structural match

This column compares the streamed reply with the non-streamed one: tool names and top-level argument keys in call order, and whether content and reasoning are present. It does not compare values, so it can pass when a scenario fails. For `call-id-roundtrip` it compares the first replies. In the JSON report, these rows have the check ID `stream_equals_nonstream` and `"comparison": "structural"`.

## Responses API

Agent CLIs such as Codex CLI use `/v1/responses` instead of `/v1/chat/completions`. `--api responses` sends the same scenarios there, and `--api both` tests both APIs and adds an `api` column.

```sh
canitoolcall probe --base-url http://localhost:8000/v1 --model M --api both
```

The checks are the same, plus stream consistency: the stream must end properly, and its final events must agree with the deltas. The [wire shapes and their sources](probe-responses-api.md) are on a separate page.

## Keys and safety

- **No key is sent unless you set one.** The probe reads `$CANITOOLCALL_API_KEY`, or the variable you name with `--api-key-env`. It never reads `OPENAI_API_KEY` unless you name it.
- **The key goes only in the `Authorization` header of requests to `--base-url`.** Redirects are not followed.
- **Proxies see traffic to other machines.** The probe follows `http_proxy` and `https_proxy`, except for a server on `localhost`, a loopback address or `0.0.0.0`. With a plain `http://` URL, the proxy receives the key too. Before 0.5.0, requests to a local server also went through the proxy: there, set `NO_PROXY=localhost,127.0.0.1`. The first reachability check always connects directly, so the server must also be reachable without the proxy.
- **Plain `http://` with a key is refused** for hosts other than localhost, unless you pass `--allow-insecure`.
- **A key with a line break, a control character or a non-ASCII character is refused,** because a bearer token cannot contain one. Nothing is sent.
- **Reports filter the configured key,** but a changed or partial echo can get through. Keep detailed output private.

The MCP server's `probe` tool has stricter rules, set by the operator. See [agent client setup](agent-clients.md).

## Exit codes

| Code | Meaning |
|---:|---|
| 0 | everything passed, warnings included |
| 1 | at least one `fail` or `error` |
| 2 | wrong usage, a refused key, or a server that could not be reached |

## Share a result

```sh
canitoolcall probe --base-url http://localhost:8000/v1 --model M --summary-json summary.json
```

The [summary](../spec/README.md#probe-summary-json) has scenario outcomes and counts. It leaves out the model, endpoint, replies, reasoning, arguments and messages. Read it before you share it. `--summary-json -` writes it to stdout. It needs canitoolcall 0.4.0 or later.

For your own debugging, use `--json report.json`. That file contains the replies, so keep it private. The two options cannot be combined.

To compare a summary with the offline results, use the [diagnostic skill](../skills/canitoolcall-diagnose/SKILL.md) or the [Python example](../examples/README.md). Neither contacts your server. You can copy the skill folder into a compatible client's skills directory.

## Run it in CI

The repository is also a GitHub Action. It runs the probe, writes a results table to the job summary, uploads the summary JSON and fails the job when a check fails. See [the Action guide](github-action.md) for inputs, version pinning and a full workflow.

```yaml
      - uses: redd34/canitoolcall@v0
        with:
          base-url: http://localhost:11434/v1
          model: qwen3:0.6b
```

## Known limits

- This repository has no recorded probe run against a real engine yet. The tests use the mock.
- The marker list covers the `markers` in each family's `family.json` under [`fixtures/`](../fixtures), except tags that are also ordinary text (`</s>`, `<response>` and `<tool_response>`) and Seed-OSS's `<seed:cot_budget_reflect>` note. It does not cover every special token in the [format notes](formats/README.md), such as `<|im_user|>` or `[SYSTEM_PROMPT]`, or other model formats. A call written into the content as plain JSON, without markers, is not recognised as a leak.
- `nested-args` checks that the required values are there, have the right type and are not empty. It does not compare them with the request.
- `forced-tool-choice` fails on servers that do not support `tool_choice`. You cannot skip a scenario.
