# Pointing `probe` at a hosted provider

`canitoolcall probe` works against any OpenAI-compatible endpoint, so it needs
nothing provider-specific to run against OpenRouter, Groq, Together, Fireworks
or DeepInfra. This page gives the base URL, the model-name format and one
command for each.

**What is and is not verified.** The commands below were checked against the
probe's CLI and code, and against each provider's own documentation as read on
2026-12-11. **None of them has been run against a live account**: the project
has no provider keys. So this page shows no probe output from a provider. If
you run one, please say how it went on
[#26](https://github.com/redd34/canitoolcall/issues/26).

## Before you run it

- **The key.** `--api-key-env` takes the *name* of an environment variable that
  already holds a real key for that provider. The probe never creates, stores
  or asks for a key, and a key is never passed on the command line. Without
  `--api-key-env` only `$CANITOOLCALL_API_KEY` is read, and if that is unset no
  key is sent. The key goes in the `Authorization: Bearer` header, only to
  `--base-url`, and is not logged. Redirects are not followed. A key is refused
  over plain `http://` to a host other than localhost unless you pass
  `--allow-insecure`; every base URL below is `https://`.
- **The base URL** is the API root. The probe appends `/chat/completions` to it
  (a trailing `/` is dropped first), so a root with a path prefix such as
  `/api/v1` or `/v1/openai` is used as written.
- **It spends your credit.** One run sends 18 requests: 9 scenarios, each
  without and with streaming. `--no-stream` halves that. The requests set no
  `max_tokens`, so the provider's default applies.
- **Pick a model that supports tool calls.** The model names below are the ones
  each provider's documentation used on 2026-12-11. Catalogs change, so check
  the provider's model list and replace the name if it is gone.
- **Results are yours.** The report describes one model on your account at the
  time you ran it. It is printed (and written to the file you name with
  `--json`) and sent nowhere: there is no `--submit` flag, and nothing here
  feeds the public matrix.

## Providers

| Provider | Base URL | Model name format | Key variable in the provider's docs |
|---|---|---|---|
| OpenRouter | `https://openrouter.ai/api/v1` | `vendor/model`, e.g. `google/gemini-3-flash-preview` | `OPENROUTER_API_KEY` |
| Groq | `https://api.groq.com/openai/v1` | a bare id or `vendor/model`, e.g. `llama-3.3-70b-versatile`, `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| Together | `https://api.together.ai/v1` | `Org/Model`, e.g. `MiniMaxAI/MiniMax-M3.1-Flash` | `TOGETHER_API_KEY` |
| Fireworks | `https://api.fireworks.ai/inference/v1` | `accounts/<account>/models/<model>`, e.g. `accounts/fireworks/models/kimi-k2-instruct-0905` | `FIREWORKS_API_KEY` |
| DeepInfra | `https://api.deepinfra.com/v1/openai` | `Org/Model`, e.g. `deepseek-ai/DeepSeek-V4-Flash-0731` | `DEEPINFRA_API_KEY` |

The variable names are only the ones the providers' examples use. Any name
works, as long as you pass the same one to `--api-key-env`.

### OpenRouter

```sh
export OPENROUTER_API_KEY=...   # your own key
canitoolcall probe --base-url https://openrouter.ai/api/v1 \
  --model google/gemini-3-flash-preview --api-key-env OPENROUTER_API_KEY
```

OpenRouter routes one model name to several upstream providers, so two runs can
reach different backends. Models that accept tools are listed at
<https://openrouter.ai/models?supported_parameters=tools>.

### Groq

```sh
export GROQ_API_KEY=...
canitoolcall probe --base-url https://api.groq.com/openai/v1 \
  --model openai/gpt-oss-20b --api-key-env GROQ_API_KEY
```

### Together

```sh
export TOGETHER_API_KEY=...
canitoolcall probe --base-url https://api.together.ai/v1 \
  --model MiniMaxAI/MiniMax-M3.1-Flash --api-key-env TOGETHER_API_KEY
```

### Fireworks

```sh
export FIREWORKS_API_KEY=...
canitoolcall probe --base-url https://api.fireworks.ai/inference/v1 \
  --model accounts/fireworks/models/kimi-k2-instruct-0905 --api-key-env FIREWORKS_API_KEY
```

### DeepInfra

```sh
export DEEPINFRA_API_KEY=...
canitoolcall probe --base-url https://api.deepinfra.com/v1/openai \
  --model deepseek-ai/DeepSeek-V4-Flash-0731 --api-key-env DEEPINFRA_API_KEY
```

Note the order: `/v1/openai`, not `/openai/v1`.

## Reading the result

The table and exit codes are the ones described in the
[README](../README.md#probe-a-live-server). A wrong or missing key does not
stop the run: each request comes back as an `error` row with the provider's
HTTP status and the start of its message, and the exit code is `1`. A `fail`
on a hosted provider tells you about that provider's serving stack for that
model on that day. It does not say which engine or parser is behind it.

## Not verified

- No command on this page has been run against a live account (see the top).
- `--api responses`: the OpenRouter and Groq pages below describe a
  `/responses` endpoint under the same base URL, which is where the probe sends
  it. The Together, Fireworks and DeepInfra pages read for this page do not
  mention one. None was tried.
- The probe sets no `User-Agent`, so Python's default is sent. Whether any of
  these providers rejects that is not known.
- DeepInfra's tool-calling page marks parallel calls as "quality may vary", so
  the `parallel-calls` scenario may fail there for reasons that are the
  model's, not the parser's.

## Sources

All read on 2026-12-11.

- OpenRouter: [quickstart](https://openrouter.ai/docs/quickstart) (base URL, key variable),
  [API overview](https://openrouter.ai/docs/api/reference/overview) (`/api/v1/chat/completions`, `vendor/model` names),
  [tool calling](https://openrouter.ai/docs/guides/features/tool-calling) (example model, the tools filter).
- Groq: [OpenAI compatibility](https://console.groq.com/docs/openai) (base URL, key variable, Responses API),
  [tool use](https://console.groq.com/docs/tool-use) (models that support tools).
- Together: [OpenAI compatibility](https://docs.together.ai/docs/openai-api-compatibility) (base URL, key variable, example model),
  [serverless models](https://docs.together.ai/docs/serverless/models) (the "Function calling" column).
- Fireworks: [OpenAI compatibility](https://docs.fireworks.ai/tools-sdks/openai-compatibility) (base URL, `accounts/fireworks/models/...` names),
  [function calling](https://docs.fireworks.ai/guides/function-calling) (key variable, example model).
- DeepInfra: [chat overview](https://docs.deepinfra.com/chat/overview) (base URL, key variable, model names),
  [tool calling](https://docs.deepinfra.com/chat/tool-calling) (example model, parallel-call note).
- The probe itself: `canitoolcall probe --help` and `src/canitoolcall/probe.py`
  (`_endpoint`, `check_base_url`, `insecure_key_transport`, `_NoRedirect`), plus
  a run against the repository's mock server (`scripts/probe_mock_server.py
  --require-key-env`) to confirm that `--api-key-env` sends the key and that a
  missing key gives `error` rows.
