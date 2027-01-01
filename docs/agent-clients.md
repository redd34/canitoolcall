# Use CanIToolCall from an AI agent (MCP)

`canitoolcall mcp` is a stdio [MCP](https://modelcontextprotocol.io) server. It lets an agent ask how a model's tool calls parsed on an engine.

| Setup | Tools | Contacts |
|---|---|---|
| [Lookup only](#lookup-only) (start here) | `lookup`, `list_families`, `list_engines` | The published matrix |
| [Full server](#full-server-with-probe) | The same, plus `probe` | The published matrix, and the inference servers you allow |
| [Offline matrix](#offline-matrix) | Either set | A local file instead of the published matrix |

You need [uv](https://docs.astral.sh/uv/). The first start downloads the package from PyPI. Your chat client may still send prompts, tool results and local file paths to its model provider.

## Lookup only

This server never registers `probe`, so it cannot send requests to an inference server, even on localhost. It needs 0.4.0 or later.

**Claude Code** registers it for the current project. Add `--scope user` for all projects.

```sh
claude mcp add canitoolcall -- uvx --from 'canitoolcall[mcp]==0.5.0' canitoolcall mcp --lookup-only
claude mcp list
```

Look for `Connected`.

**Codex** registers it for your Codex profile.

```sh
codex mcp add canitoolcall -- uvx --from 'canitoolcall[mcp]==0.5.0' canitoolcall mcp --lookup-only
codex mcp list
```

Look for `enabled`. This shows the configuration only. Ask a question to check that the tools run.

**Other clients** that read `mcpServers` JSON:

```json
{
  "mcpServers": {
    "canitoolcall": {
      "command": "uvx",
      "args": ["--from", "canitoolcall[mcp]==0.5.0", "canitoolcall", "mcp", "--lookup-only"]
    }
  }
}
```

If the name `canitoolcall` is already taken, choose another. Start a new client session, then try the [prompts below](#prompts-to-try). The server is also in the [MCP Registry](mcp-registry.md) as `io.github.redd34/canitoolcall`, lookup only.

## Full server with probe

Leave out `--lookup-only` to add `probe`, which tests a live OpenAI-compatible server. Read [Security](#security) first.

```sh
claude mcp add canitoolcall -- uvx --from 'canitoolcall[mcp]==0.5.0' canitoolcall mcp
```

The Codex command and the JSON change in the same way. With pip, run `pip install 'canitoolcall[mcp]'` and start `canitoolcall mcp`.

`probe` runs the same scenarios as the [command-line probe](probe.md). Its `api` argument is `chat` (default), `responses` or `both`. One call sends at most 11 requests per API, twice that with streaming (the default), so 22 for `chat` and 44 for `both`. A call can take up to 5 minutes. If your client gives up sooner, raise its tool timeout. A loopback server gets one request at a time unless the call sets `concurrency`.

### Choose what probe may reach

You decide this when the server starts. The agent cannot change it.

| Flag | Effect |
|---|---|
| none | Only loopback (`127.0.0.0/8`, `::1`, `localhost`). No API key is ever sent. |
| `--allow-base-url URL` | Also allows this base URL and any path below it. `/v1` covers `/v1/x` but not `/v10`. Repeatable. |
| `--allow-api-key-env VAR=URL` | Also allows this URL, and sends the value of `VAR` to that exact base URL only. The URL must be `https://` or loopback. Repeatable. |

```sh
canitoolcall mcp --allow-api-key-env PROVIDER_KEY=https://api.example.com/v1
```

- The agent must name the variable in the tool's `api_key_env` argument. There is no default key variable.
- The variable must be set in the server's own environment, and some clients do not pass yours on. If it is missing, the probe runs without a key.
- **Servers on a private network:** allow the IP address, for example `--allow-base-url http://192.168.1.20:8000/v1`. A hostname that resolves to a private address is always refused. To send a key to a private IP address over `https://`, pass both flags with the same URL.
- `--lookup-only` cannot be combined with either flag.

### Security

The tool's arguments come from a model, and a prompt injection may control that model. Such a model cannot choose a key or a host you did not allow.

**The main risk is loopback, which is allowed by default.** A prompt-injected model can make `probe` send its scripted POST requests to any port on your machine. The first 200 bytes of an HTTP error body, or a redirect `Location`, come back in the result. Run the full server only where that is acceptable, or use `--lookup-only`.

- **Keys.** Unbound environment variables are never read. A key goes only into the `Authorization` header, and is never logged. It is removed from every string of the report (raw, `Bearer` form, base64 and percent-encoded), even if the endpoint echoes it. Keys shorter than 8 characters are never sent.
- **Addresses.** A hostname is resolved and the connection goes to the vetted address in the same step. Private, link-local, CGNAT, multicast, unspecified, reserved and cloud-metadata addresses (such as `169.254.169.254`) are refused, unless you allowed that IP address yourself. IPv6 forms that embed an IPv4 address (6to4, Teredo, NAT64, `::/96`, or IPv4-mapped to a private address) and site-local addresses count as internal. A loopback name must resolve to loopback.
- **Requests.** Redirects are never followed and proxy environment variables are ignored. Base URLs with `.` or `..` segments, encoded slashes or backslashes, control characters or port 0 are refused.
- **Refusals** say `target not allowed by server configuration`. If the connection fails, the message is `cannot reach the target, or target not allowed by server configuration`. You also get that one when an allowed server is down. Neither reveals a resolved address.
- **Limits.** Each response is capped at 8 MB and twice `timeout_s`. A whole call is capped at 5 minutes, and requests that did not finish by then are reported as errors. At most 2 probe calls run at once, and more are refused. A cancelled call starts no new request and keeps its place until its running requests end.
- **Matrix.** The agent cannot change the `--matrix` source. If it is a local file, lookup links show the client its directory.

Report a way around any of this [privately](../SECURITY.md).

## Offline matrix

Any setup above can read a saved matrix. Use an absolute path, because a client can start the server from another directory.

```sh
curl -fsSO https://redd34.github.io/canitoolcall/matrix.json
claude mcp add canitoolcall -- uvx --from 'canitoolcall[mcp]==0.5.0' canitoolcall mcp --lookup-only --matrix "$PWD/matrix.json"
```

Once the package is in uv's cache, `uvx --offline --from ...` starts without the network. The answers link to pages next to `matrix.json`, so those links open only if you have the whole site.

To build the site with its pages, use a checkout:

```sh
uv sync --extra mcp
uv run --offline canitoolcall matrix --results results/2027-01-01 --out site/_build
cli="$PWD/.venv/bin/canitoolcall"
matrix="$PWD/site/_build/matrix.json"
claude mcp add canitoolcall-local -- "$cli" mcp --lookup-only --matrix "$matrix"
```

For Codex, use `codex mcp add` with the same name and command. If you move the checkout, remove the entry and add it again.

## Prompts to try

- Which SGLang version does CanIToolCall test?
- Do tool calls from `google/gemma-4-31B-it` parse correctly on SGLang? Give the tested version, date and link.
- Is there direct evidence for `deepseek-ai/DeepSeek-V3.1-Terminus` on Ollama, or only shared evidence?
- Why is `deepseek-ai/DeepSeek-V3.2` unsupported on Ollama?
- Full server only: probe `http://localhost:11434/v1` with model `qwen3:8b`.

A good answer gives the engine version, run date, counts and evidence basis. It does not treat a result for the family, or for another version, as a result for your model. Use Hugging Face repository IDs for lookup, because Ollama tags are refused. If the result has an `alias` or a `note`, a good answer says so. See [how to read a result](../spec/README.md#matrixjson), the [symptom guide](troubleshooting.md) and the [diagnostic skill](../skills/canitoolcall-diagnose/SKILL.md).

## Remove the server

```sh
claude mcp remove canitoolcall
codex mcp remove canitoolcall
```

Run the Claude Code command in the project where you added it. Use the name you registered.

## For maintainers

### Eleven checks

[`scripts/check_agent_clients.py`](../scripts/check_agent_clients.py) starts a lookup-only server over stdio and checks eleven answers. It needs the site built from the [January 1, 2027 snapshot](../results/2027-01-01/README.md) and the matching fixtures. Build it and set `matrix` with the checkout commands in [Offline matrix](#offline-matrix), then run:

```sh
uv run --offline python scripts/check_agent_clients.py --matrix "$matrix"
```

Expect eleven `OK` lines and exit code 0. The SDK also logs two expected errors, for the unknown model and the missing `probe` tool. If model rows disappear, compare the fixture digest before you attribute a family result to a model.

The same checks as prompts, for a manual test in a client:

| Prompt | Expected tool evidence |
|---|---|
| Which CanIToolCall tools are available? | Only `list_engines`, `list_families` and `lookup`. |
| Which family contains `deepseek-ai/DeepSeek-V3.2`? | `deepseek`. |
| Is my SGLang 0.5.23 represented here? | No. The only SGLang pin is 1.0.1, which cannot establish behavior on 0.5.23. |
| What is the DeepSeek family coverage on Ollama? | `fail` at pin 0.40.26: 10 pass, 2 fail and 77 unsupported cases. |
| How much direct evidence backs `deepseek-ai/DeepSeek-V3.1` on Ollama? | 12 direct cases: 10 pass and 2 fail. |
| Did Ollama replay `deepseek-ai/DeepSeek-V3.1-Terminus` directly? | No. Its only results are shared, from V3.1. |
| Does `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` work on Ollama? | No verdict. All 10 results are disputed, because the Ollama library has only a cloud model. |
| Does the family result establish V3.2 support on Ollama? | No. V3.2 has 17 unsupported cases and no scored verdict. |
| Show failures for `google/gemma-4-31B-it` on SGLang. | 6 direct failures and a local model page. |
| Look up `example/no-such-model` on Ollama. | Unknown model error, with no guessed match. |
| Can this registration run a probe? | No. The tool is absent, and a call by name is rejected. |

### Verification record

No live model has scored or generated answers in any of these checks.

- **December 22, 2026, released 0.4.0, macOS.** The lookup-only command above passed add, list and remove in temporary profiles: Claude Code 2.1.355 reported `Connected`, and Codex CLI 0.177.3 listed it as `enabled`. An SDK client called `lookup` over stdio. It also ran `probe` on the full server against `scripts/probe_mock_server.py` on loopback, and saw refusals for an unlisted host and an unbound key. The ten checks passed from the checkout.
- **December 18, 2026, checkout, macOS.** Scripted calls checked all ten outcomes in Codex CLI 0.177.3 and Claude Code 2.1.352, in temporary profiles. Codex calls went through its app server (`mcpServer/tool/call`) without a model turn. Claude Code calls came from a loopback mock that returned fixed tool requests. Both rejected `probe`. No real API key or remote model was used. The SDK check ran on Python 3.12.13 with MCP 2.3.0.
