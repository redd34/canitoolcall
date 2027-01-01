# My tool call broke

Look for your symptom in the [known parser bugs](https://redd34.github.io/canitoolcall/findings/index.html), which say which tested versions fail and pass. If it is not there, find it below and follow the steps. The linked examples are parser failures on SGLang 1.0.0 that you can replay offline. SGLang 1.0.1 fixes [three calls become one](gemma4-streaming.md). The other two still fail there.

| Symptom | Check first | Example |
|---|---|---|
| The call arrives as text in `content` | [Is a tool parser enabled](#2-check-your-parser-settings), and is it the right one for this model? | |
| Arguments are cut off or are not valid JSON | Does it also happen without streaming? Did the reply hit its token limit? | [Arguments end inside a string](malformed-arguments.md) |
| Several calls arrive as one | Does each streamed call have its own `index`? | [Three calls become one](gemma4-streaming.md) |
| Reasoning arrives but no call | Does the [raw output](#5-see-the-raw-output) contain a call after the reasoning? | [Missing call after reasoning](missing-call-after-reasoning.md) |
| It works without streaming but not with it | Look at the raw stream events before your client joins them | [Three calls become one](gemma4-streaming.md) |
| The model or engine version has no parser | Look for `unsupported` in the lookup, and its reason | |

## 1. Find the model's repository ID

Use the Hugging Face ID, such as `Qwen/Qwen3-8B`, not an Ollama tag or the name of a quantized build. Note your engine version too.

## 2. Check your parser settings

Open your model family in the [format notes](formats/README.md). Under "Engine parser mapping" it names the parsers for each engine. vLLM and SGLang often use different names for the same format.

- **vLLM:** `--enable-auto-tool-choice`, `--tool-call-parser` and `--reasoning-parser`
- **SGLang:** `--tool-call-parser` and `--reasoning-parser`
- **llama.cpp:** the parser follows from the chat template, so check the template
- **Ollama:** there is no flag. Run `ollama show --modelfile YOUR_MODEL`. A `PARSER` line names the built-in parser. Without that line, Ollama works from the model's template instead (gpt-oss is an exception)

## 3. Look up the parser results

```sh
uvx canitoolcall lookup Qwen/Qwen3-8B --engine vllm
```

This reads the published matrix and does not contact your server. Compare the tested version with yours. See [reading a lookup](../README.md#reading-a-lookup).

- **`fail` alone says little.** One failing fixture makes the whole row `fail`, and most vLLM and SGLang rows are `fail`. Open the linked page and look for a case like yours.
- **`shared`** evidence comes from another model with the same format.
- **"was not tested"** above the table means your model has the same chat template and tokenizer as the tested model shown.
- **`unsupported`** means there is no verdict, not a pass.
- **`disputed`** results are not counted, because we doubt that they describe a real server. The row says why. Test your own server instead.
- **Ollama:** results describe the Ollama library's build of a model. Results at `7af39318` for Qwen3 and DeepSeek-V3.1, and all results for Devstral-Small-2 and Magistral-Small-2509, used a parser the library model [does not select](DESIGN.md#known-fidelity-limits), so they do not apply to `ollama run`. Nor do the results for Nemotron-3-Ultra, which the library has only as a cloud model.

If lookup fails with `CERTIFICATE_VERIFY_FAILED`, your Python may have no CA certificates. This can happen with the python.org build on macOS. Run its `Install Certificates.command`, or set `SSL_CERT_FILE=/etc/ssl/cert.pem`.

## 4. Probe your server

```sh
uvx canitoolcall probe --base-url http://localhost:8000/v1 --model YOUR_MODEL
```

This sends 22 scripted requests, half of them streaming. Compare the `non-stream` and `stream` columns. For a slow local server, add `--concurrency 1 --timeout 300`. The [probe guide](probe.md) explains each scenario.

## 5. See the raw output

This is the model's text before a parser changes it. We have tried the vLLM and SGLang methods on [live servers](replay.md#on-live-servers) with one small model. The Ollama method comes from its documentation and source, and we have not run it.

- **vLLM:** add `"return_token_ids": true` to the [chat request](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/serving/online_serving/openai_compatible_server.md). Decode `choices[0].token_ids` with the model's tokenizer and `skip_special_tokens=False`.
- **SGLang:** the same option works without streaming, and the IDs are in `choices[0].response_token_ids`.
- **Ollama, with a `PARSER` line:** start the server with `OLLAMA_DEBUG=2` and look for `builtin parser input` in the [server log](https://docs.ollama.com/troubleshooting). The log then contains your model's replies.

On vLLM and SGLang, `canitoolcall replay` decodes the saved reply for you, runs it through the engine's parser again and says whether [the parser or the model](replay.md) is at fault.

## 6. Read the combination

| Lookup | Probe | Suggests | Does not prove |
|---|---|---|---|
| a failing fixture like yours, with your parser names | the same kind of failure | The engine's parser | That it is the same bug. Compare the raw output |
| no failing fixture like yours | fails in both modes | Settings, chat template, engine version or the model's output | That the parser is fine for your input |
| any | only streaming fails | The engine's streaming parser | That the parser is at fault. Two requests can produce different text |
| any | `error` | The server refused the request or timed out. Read the message under `problems` | Anything about the parser |
| any | all pass, your app fails | Your client, or a request unlike the probe's | That the server handles every request |
| unsupported | any | Nothing about the parser | That the engine cannot do it |

Never run a tool call that you had to guess from broken text.

## 7. Report it

- **The matrix disagrees with what you see:** use **Report a mismatch** on the result page, or the [mismatch form](https://github.com/redd34/canitoolcall/issues/new?template=result_mismatch.yml).
- **The engine's parser is wrong:** check [what we already reported](upstream-reports.md), then report it to the engine. Follow its rules on AI-written reports.
- **CanIToolCall itself is wrong:** open a [bug report](https://github.com/redd34/canitoolcall/issues/new?template=bug_report.yml).

Include the model ID, engine version, parser flags, whether you were streaming, and a fixture ID or a [probe summary](probe.md#share-a-result). Leave out keys, private URLs and private prompts.

An AI agent can follow the same steps with the [diagnostic skill](../skills/canitoolcall-diagnose/SKILL.md).
