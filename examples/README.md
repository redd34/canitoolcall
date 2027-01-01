# Diagnose a tool-call problem from a local client

Two small examples that read parser replay results from a matrix. Neither contacts an inference server. To work from a symptom instead, start at [troubleshooting](../docs/troubleshooting.md).

## Look up one model from the command line

[diagnose.py](diagnose.py) prints the replay result for a model and engine, and can add a local probe summary. From a checkout, after `uv sync`, build a site from the January 1, 2027 snapshot and run it offline:

```sh
uv run --offline canitoolcall matrix --results results/2027-01-01
uv run --offline python examples/diagnose.py deepseek-ai/DeepSeek-V3.2 \
  --engine ollama --matrix site/_build/matrix.json
```

The [snapshot](../results/2027-01-01/README.md) has 17 unsupported fixtures for this model on Ollama 0.40.26, with the reason. No parser verdict exists, so this neither confirms nor rules out support.

- **Newest results:** use `--published` instead of `--matrix`. Only the public [matrix.json](https://redd34.github.io/canitoolcall/matrix.json) is fetched.
- **Your own probe:** add `--summary summary.json`, written by `probe --summary-json summary.json`. The example shows its counts and lists failed or errored checks. It rejects detailed reports. The summary names no model or engine, so check those yourself.
- **Links:** keep the HTML pages beside the matrix. Local links contain file paths, so review them before sharing.
- **Exit codes:** 0 means the example ran, even for a failing replay. Unknown models, family names and invalid inputs return 2.

If the fixtures have changed since the snapshot, lookup reports the family only, with no verdict for your model. See [reading a lookup](../README.md#reading-a-lookup).

## Show evidence from a client's tool-call error path

[client_diagnostic.py](client_diagnostic.py) is for agent frameworks and chat clients. When a tool call from a local model fails to parse, call `diagnose()` with the engine, the engine version if known, and the model's repository ID. It returns the original error followed by the newest replay for that model and engine, plus structured data (`outcome`, the lookup cell, `version_matches`). It never raises.

```python
from client_diagnostic import diagnose

found = diagnose(
    str(err), engine="vllm", engine_version="0.36.0", model="Qwen/Qwen3-8B", matrix="site/_build/matrix.json"
)
show_user(found.text)  # found.outcome and found.data are for logs or a richer UI
```

| `outcome` | What the text says |
|---|---|
| `fail`, `soft_pass`, `pass`, `error` | Status and counts, the engine pin and run date, and a link to the model page. `fail` points to the page, which lists the failing fixtures. Shared-only evidence names the reference models it came from and says it is not this model. |
| `disputed` | No verdict, because we doubt that the results describe a real server. The text gives the reasons. When some results are disputed but the status stands, the outcome is that status and the text says how many were left out. |
| `unsupported` | No scored replay. The linked page records the reason. |
| `family_only` | The run could not be attributed to models, so there is no verdict for this model. |
| `unknown_model`, `unknown_engine`, `no_replay` | The matrix has nothing for this query. Family names and partial matches are treated as unknown, not guessed. |
| `unavailable` | The matrix could not be read. The text is the bare original error. |

When the engine version is given, the text says whether it matches the tested pin. It ignores a leading `v` and a local `+build` label, and accepts an abbreviated commit hash. Pass a repository ID such as `Qwen/Qwen3-8B`; a local alias such as an Ollama tag is reported as unknown. An untested repository with the same template and tokenizer files as a tested model gets that model's outcome, and the text says so. The lookup JSON has reason codes for unsupported cases (`unsupported_reasons`) and the IDs of failing fixtures (`failing_fixtures`). The text shows neither, and links the page that lists both. The matrix is loaded once per source and process with a 3-second timeout.

Try it offline with the January 1, 2027 snapshot:

```sh
uv run --offline canitoolcall matrix --results results/2027-01-01
uv run --offline python examples/client_diagnostic.py deepseek-ai/DeepSeek-V3.2 \
  --engine llamacpp --engine-version a25c9865 --matrix site/_build/matrix.json
uv run --offline python examples/client_diagnostic.py mistralai/Devstral-Small-2-24B-Instruct-2512 \
  --engine llamacpp --matrix site/_build/matrix.json
uv run --offline python examples/client_diagnostic.py deepseek-ai/DeepSeek-V3.2 \
  --engine mlx_lm --engine-version 0.31.0 --matrix site/_build/matrix.json --json
```

The first shows a failing result with direct evidence, the second a pass that comes only from another model's fixtures, and the third an unsupported result for an older mlx-lm than the one tested. `--published` uses the public matrix instead.

### Without a dependency

A client that will not add `canitoolcall` can read `matrix.json` with the standard library. This follows the [matrix contract](../spec/README.md#matrixjson). Unlike the library, it does not validate page paths or escape control characters in matrix text, so do both before showing the output.

```python
import json
import urllib.request
from urllib.parse import urljoin


def replay(matrix_url: str, engine: str, model: str) -> dict | None:
    with urllib.request.urlopen(matrix_url, timeout=3) as resp:
        data = json.load(resp)
    if not data["schema_version"].startswith("1."):
        return None  # unknown major version: ignore rather than misread
    families = [f for f, info in data.get("family_info", {}).items() if model in info.get("models", [])]
    cells = [c for c in data["cells"] if c["engine"] == engine and c["family"] in families]
    if len(families) != 1 or not cells:
        return None  # unknown model, or no replay on this engine
    cell = max(cells, key=lambda c: c["run_at"])  # newest version of the engine
    row = cell.get("models", {}).get(model)  # None: family result only, no verdict for this model
    page = (row or {}).get("page", cell["page"])
    return {
        "engine_version": cell["engine_version"],
        "run_at": cell["run_at"],
        "model_row": row,
        "url": urljoin(matrix_url, page),
    }
```

`model_row` holds `status`, `counts` and `evidence.basis` (`direct`, `shared`, `mixed` or `unscored`). Check `disputed` too: when its `headline_withheld` is true there is no verdict, and `status` reads `unsupported`. On the January 1, 2027 snapshot, this function returned the same status, counts, basis and page as `diagnose()` for the three commands above.

### Inside LangChain (untested)

LangChain puts tool calls whose arguments fail to parse in [`AIMessage.invalid_tool_calls`](https://reference.langchain.com/python/langchain-core/messages/ai/AIMessage). Each entry is an [`InvalidToolCall`](https://reference.langchain.com/python/langchain-core/messages/tool/InvalidToolCall) with an `error` string (typed `str | None`). We have not run this snippet. LangChain is not a dependency of this repository.

```python
response = model_with_tools.invoke(prompt)  # a chat model pointed at your local server
for bad in response.invalid_tool_calls:
    found = diagnose(
        bad["error"] or "Malformed tool call",
        engine="vllm",
        engine_version="0.36.0",
        model="Qwen/Qwen3-8B",
        matrix="site/_build/matrix.json",
    )
    print(found.text)
```

`invalid_tool_calls` only lists calls that the server extracted but whose arguments did not parse. If the server's parser never recognized a call, the client receives plain text, and `invalid_tool_calls` stays empty. Run the diagnostic when a tool was expected but none arrived as well.
