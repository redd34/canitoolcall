# Probe a hosted provider

`canitoolcall probe` works against any OpenAI-compatible endpoint. This page has the base URL, model-name format and a command for OpenRouter, Groq, Together, Fireworks and DeepInfra.

**None of these commands has been run against a live account.** The project has no provider keys. They follow each provider's documentation as read on 2026-12-11. If you run one, please [open an issue](https://github.com/redd34/canitoolcall/issues/new/choose) and say how it went.

## Before you run it

- **It spends your credit.** One run sends 22 requests, and `--no-stream` halves that. The requests set no `max_tokens`, so the provider's default applies.
- **The key** stays in an environment variable. Pass its *name* to `--api-key-env`. The [probe guide](probe.md#keys-and-safety) says where the key goes.
- **The base URL** is the API root. The probe appends `/chat/completions`, so a prefix such as `/api/v1` or `/v1/openai` is used as written.
- **Pick a model that supports tool calls.** Catalogs change. Check the provider's model list and replace the name if it is gone.
- **Results stay with you.** Nothing is submitted, and nothing here feeds the public matrix.

## Providers

| Provider | Base URL | Model name format | Key variable in the provider's docs |
|---|---|---|---|
| OpenRouter | `https://openrouter.ai/api/v1` | `vendor/model`, e.g. `google/gemini-3-flash-preview` | `OPENROUTER_API_KEY` |
| Groq | `https://api.groq.com/openai/v1` | a bare id or `vendor/model`, e.g. `llama-3.3-70b-versatile`, `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| Together | `https://api.together.ai/v1` | `Org/Model`, e.g. `MiniMaxAI/MiniMax-M3.1-Flash` | `TOGETHER_API_KEY` |
| Fireworks | `https://api.fireworks.ai/inference/v1` | `accounts/<account>/models/<model>`, e.g. `accounts/fireworks/models/kimi-k2-instruct-0905` | `FIREWORKS_API_KEY` |
| DeepInfra | `https://api.deepinfra.com/v1/openai` | `Org/Model`, e.g. `deepseek-ai/DeepSeek-V4-Flash-0731` | `DEEPINFRA_API_KEY` |

Any variable name works, as long as you pass the same one to `--api-key-env`.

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

The [probe guide](probe.md#how-it-judges) explains the table and exit codes. A wrong or missing key does not stop the run. Each request becomes an `error` row with the provider's HTTP status and the start of its message, and the exit code is 1.

A `fail` describes that provider's serving stack for that model on that day. It does not say which engine or parser is behind it. DeepInfra's documentation says the quality of parallel calls may vary, so `parallel-calls` can fail there because of the model.

Two things are unknown: whether any provider rejects Python's default `User-Agent`, which the probe sends, and how `--api responses` behaves. OpenRouter and Groq document a `/responses` endpoint under the same base URL. The pages read for the other three do not mention one.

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
