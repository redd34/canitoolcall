# Security policy

## Supported versions

Only the latest release on PyPI and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through GitHub's private vulnerability reporting, at <https://github.com/redd34/canitoolcall/security/advisories/new> (the repository's **Security** tab, **Report a vulnerability**). Include the version or commit, the command you ran, and what happened. We aim to acknowledge reports within a week and to agree a disclosure date with you once a fix is ready.

## Scope

In scope:

- **`canitoolcall probe`.** It sends your API key (from `$CANITOOLCALL_API_KEY` or the variable named by `--api-key-env`) to the `--base-url` you give it. The key must only ever go in the `Authorization` header of requests to that URL: never to another host (redirects are not followed), never over plain http to a non-loopback host without `--allow-insecure`, and never in logs, reports, JSON output or error messages. One exception is expected: the CLI follows `http_proxy`, so a proxy you configure sees the key when the URL is plain `http://` on another machine. Requests to a loopback address never use a proxy. See [Keys and safety](docs/probe.md#keys-and-safety). Any other leak of the key is a vulnerability.
- **The MCP server (`canitoolcall mcp`).** Its tool arguments may come from a prompt-injected model. Any way for a tool caller to make `probe` reach a target the operator did not allow, to read or send an environment variable that is not bound to that exact URL, or to recover a key from a result is a vulnerability. So is any way to run `probe` on a server started with `--lookup-only`. Requests to loopback are allowed by default and are not a vulnerability. The [MCP page](docs/agent-clients.md#security) lists the guarantees.
- **The GitHub Action (`action.yml`).** A key in the job log, the summary or the uploaded artifact, a model reply or endpoint in the summary or artifact, or text from an input or a server reply that runs as shell or as a workflow command, is a vulnerability. The [Action docs](docs/github-action.md) list the known limits of its key filter.
- **The matrix site generator.** It renders data from results files, including raw model outputs and engine error messages, into HTML. Any way to inject script or markup into the generated site is a vulnerability.
- **The CI workflows.** The only repository secret they read is an optional `HF_TOKEN`, which the nightly workflow uses to download public files from Hugging Face. The nightly does not run on pull requests. The release workflow publishes with PyPI trusted publishing. Any way for a pull request to obtain that token or a write token, or to publish, is a vulnerability.
- **Fixture loading.** Fixtures are data. Code execution from a fixture or `family.json` file is a vulnerability. Tokenizer pins must name the family's reference model (or its declared mirror) at a full commit sha, and only the reviewed pins in `canitoolcall.adapters.base.REMOTE_CODE_ALLOWLIST` may load repository code (`trust_remote_code`).

Out of scope:

- **Bugs in the inference engines.** Bugs in vLLM, SGLang, llama.cpp, Ollama, transformers or mlx-lm go to those projects. If a parser bug has security impact, report it to that engine's security contact.
- **Engine setup scripts.** `scripts/engines/*.sh` download and run pinned third-party engine code in isolated local environments by design.
