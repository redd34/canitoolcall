# Run a live probe in GitHub Actions

The [composite Action](../action.yml) runs [`canitoolcall probe`](probe.md) against an OpenAI-compatible server that your job starts or can reach. It installs uv with a pinned `astral-sh/setup-uv` revision, then runs the CLI with `uvx`. For offline parser tests, use the [pytest plugin](pytest-integration.md).

> **Check your Action revision.** Since 0.4.0 the Action publishes only a [probe summary](../spec/README.md#probe-summary-json), whichever CLI version it runs. The older Action at `@v0.3.0` can upload detailed reports. The moving `@v0` tag follows releases. Pin a reviewed Action commit with `uses: redd34/canitoolcall@<40-character SHA>` to select its behavior. The `version` and `package` inputs select the CLI only.

## What the Action publishes

The Action keeps the CLI's detailed JSON in memory. The summary file and the optional artifact contain only `schema_version`, counts by status and one row per check (`scenario_id`, `api`, `stream`, `check`, `status`). The Markdown job summary shows counts, exit code and a results table. Both leave out the model, endpoint, timestamps, replies, reasoning, tool arguments, warnings and diagnostic text. A completed probe's raw CLI table stays out of the step log.

| `exit-code` | Meaning | `report` output |
|---|---|---|
| `0` | No failed or errored checks. Warnings do not fail a run. | Path to the new summary JSON |
| `1` | At least one check failed or errored. | Path to the new summary JSON |
| `2` | Setup, usage, connectivity, report validation or write failure. | Empty. No artifact is uploaded. |

A failed install counts as a setup failure even if `uvx` exits 1. Without a report, the Action leaves any previous file untouched, so read the step's `report` output to find this run's result. Installation, connection and argument errors are in the step log.

For details, rerun the probe locally with `--json private-report.json` and keep that file private. See [sharing a result](probe.md#share-a-result).

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `base-url` | (required) | API root of the server, e.g. `http://localhost:11434/v1` |
| `model` | (required) | model name sent in each request |
| `api-key-env` | `""` | the **name** of the environment variable that holds the API key, never the key. Set the variable from a secret in the step's `env:`. Empty uses canitoolcall's default, `CANITOOLCALL_API_KEY`; an unset variable means no key is sent. |
| `args` | `""` | extra `probe` arguments, split on whitespace with no shell quoting, e.g. `--no-stream --timeout 120` |
| `version` | the current release (`0.5.0`) | canitoolcall release installed from PyPI |
| `package` | `""` | install this instead of `canitoolcall==<version>` (passed to `uvx --from`), e.g. a checkout path or a git URL |
| `json-report` | `canitoolcall-probe.json` | Relative path for the summary in an existing directory. Each component must start with an ASCII letter, digit or underscore. Remaining characters can also include dots and hyphens. Use a `.json` suffix. No symlinks or glob patterns. |
| `artifact-name` | `canitoolcall-probe` | Name of the uploaded summary artifact. An empty string skips upload. |

Give each step a distinct `json-report` and `artifact-name`, for example `probe-qwen3.json` and `probe-qwen3`. A new validated summary replaces the previous file atomically. The Action reserves `--json` and `--summary-json` and rejects both in `args`.

## Version tags

`@v0` moves to each new release once that release is on PyPI (see [the release procedure](PUBLISHING.md#6-update-the-github-action)). `@v0` users then get the new Action and its new default `version`. Release tags such as `@v0.3.0` do not move. A full commit SHA is the strictest pin.

## Keys

The Action never takes a key as an input. Put the key in a secret, expose it to the step under a variable name, and pass that name:

```yaml
      - uses: redd34/canitoolcall@v0
        env:
          PROVIDER_KEY: ${{ secrets.PROVIDER_KEY }}
        with:
          base-url: https://api.example.com/v1
          model: some-model
          api-key-env: PROVIDER_KEY
```

- **Sending.** The [probe's key rules](probe.md#keys-and-safety) apply. For plain `http://` to a host other than localhost, add `--allow-insecure` to `args`.
- **Selecting.** The Action rejects `--api-key-env` in `args`, so that the probe and the log filter use the same key. An `api-key-env` that is not a valid variable name, such as a pasted key, fails with exit code 2 and is not printed.
- **Filtering.** If setup fails before there is a report, the Action filters the key from CLI errors, including trimmed echoes, common header forms, URL encoding and base64. It cannot catch every fragment or transformation, and a very short key can mask ordinary text. Use a long, unique key, trusted packages and trusted servers.
- **Still visible.** Job logs and workflow inputs can show endpoint and model names. Keep secrets out of those inputs.
- **Injection.** Inputs reach the shell through environment variables, never as script text. The probe's output is wrapped in `::stop-commands::`, so text quoted from the server cannot act as a workflow command.

## Example: probe Ollama in the job

> **Untested.** This workflow has not been run. It follows Ollama's [Linux install docs](https://github.com/ollama/ollama/blob/v0.40.16/docs/linux.mdx) and [OpenAI compatibility docs](https://github.com/ollama/ollama/blob/v0.40.16/docs/api/openai-compatibility.mdx) at v0.40.16, the latest release on 2026-11-19. `OLLAMA_VERSION` is read by [`install.sh`](https://ollama.com/install.sh). The job downloads the model weights (several hundred MB). A CPU runner answers slowly, hence the longer timeout.

```yaml
name: tool-calling probe

on:
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  probe:
    runs-on: ubuntu-24.04
    timeout-minutes: 60
    steps:
      - name: install and start Ollama
        env:
          OLLAMA_VERSION: 0.40.16
        run: |
          curl -fsSL https://ollama.com/install.sh | sh
          for _ in $(seq 60); do curl -fsS http://localhost:11434/api/version && break; sleep 1; done
          ollama pull qwen3:0.6b

      - uses: redd34/canitoolcall@v0   # or a full commit SHA, see "Version tags" above
        with:
          base-url: http://localhost:11434/v1
          model: qwen3:0.6b
          args: --timeout 300 --concurrency 1
```

The same shape should work for another server you start in the job, such as `vllm serve` or `llama-server`, or for one the runner can already reach. Pass `api-key-env` if it needs a key.

## The self-test

[`action-selftest.yml`](../.github/workflows/action-selftest.yml) runs the Action from this checkout against the probe tests' [mock server](../scripts/probe_mock_server.py), which serves hand-written answers, not a model. It checks that:

- a conforming mock passes with the checkout. On `main` and manual runs it also passes with the released version. Pull requests skip that step because they may change the mock.
- the key named by `api-key-env` reaches the server
- a mock that streams a tool-call delta without `index` fails with exit code 1
- an invalid `api-key-env` and an unreachable endpoint fail with exit code 2, and the latter leaves an old report unpublished
- every summary has only the documented fields

`tests/probe/test_github_action.py` runs the Action's shell steps locally with `bash`.

To try the mock yourself:

```sh
uv sync
uv run python scripts/probe_mock_server.py --port 8011 &
uv run canitoolcall probe --base-url http://127.0.0.1:8011/v1 --model mock-model --summary-json report.json
uv run python scripts/probe_summary.py report.json   # the Markdown the action writes to the job summary
```

## Loopback pilot

This test runs the Action's shell steps twice against the mock on `127.0.0.1`, with the CLI from the checkout and the Chat Completions API. The first run omits the tool-call index in the streamed `parallel-calls` reply. The second restores it. Nothing else changes.

```sh
uv run --offline pytest -q tests/probe/test_github_action.py -k loopback_pilot
```

| Mock configuration | Pass | Fail | Error | Skip | Exit |
|---|---:|---:|---:|---:|---:|
| Before, missing index | 29 | 1 | 0 | 0 | 1 |
| After, index present | 30 | 0 | 0 | 0 | 0 |

The test compares every outcome. Only the streamed `parallel-calls` verdict changes. The local run replaces the package installer and does not upload. The hosted self-test covers both. These are scripted replies, so they say nothing about a real model or engine.
