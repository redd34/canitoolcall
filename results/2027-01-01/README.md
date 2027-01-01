# Six-engine snapshot, January 1, 2027

These reports were made by hand on one Mac (macOS, `darwin-arm64`, Python 3.12.13), not by the nightly workflow. Every engine replayed its pinned version with the same 662 fixtures, offline and without model weights. The source was a clean checkout of commit `5c975b6`, which each report records in full as `run.suite_commit`.

Fixture digest `9ab6f1cef82b582c2e8222079f3085e4f984724dbf369b7d8cb1a853824c7a8e`. The nightly validator counted 582 failed cases and zero harness errors.

<!-- BEGIN generated:snapshot-table (uv run python scripts/coverage_facts.py) -->
| Engine | Pin | Python | Pass | Soft pass | Fail | Error | Unsupported |
|---|---|---|---:|---:|---:|---:|---:|
| llamacpp | a25c9865 | 3.12.13 | 322 | 69 | 145 | 0 | 126 |
| mlx_lm | 0.32.2 | 3.12.13 | 200 | 113 | 46 | 0 | 303 |
| ollama | 0.40.26 | 3.12.13 | 304 | 41 | 49 | 0 | 268 |
| sglang | 1.0.1 | 3.12.13 | 381 | 91 | 158 | 0 | 32 |
| transformers | 5.27.1 | 3.12.13 | 68 | 28 | 22 | 0 | 544 |
| vllm | 0.36.0 | 3.12.13 | 397 | 101 | 162 | 0 | 2 |
<!-- END generated:snapshot-table -->

## Limits

- **The failures are not triaged.** A failing case is not always an engine bug: some come from how we judge cut-off or malformed output, and several can share one cause. The newest triage is from [November 15, 2026](../2026-11-15/triage.jsonl), for older versions of vLLM, SGLang, Ollama and transformers. It did not cover mlx-lm.
- **vLLM Rust is missing.** It needs Linux, and Docker did not start containers when this snapshot was made. Earlier the same day vLLM Rust 0.36.0 was replayed on Linux arm64 in two parts: 622 of these fixtures (470 pass, 41 soft pass, 72 fail, 39 unsupported) and the 39 Qwen4 fixtures (35 pass, 4 fail). Those reports are not here, because neither covers the whole corpus. `llama/l3-bug-type-function-key-first` was not replayed on it.
- **One platform.** Nothing here ran on Linux. The nightly runs on Linux x86_64.
- **The table counts disputed results.** The matrix leaves them out. See [disputed results](../../spec/README.md#disputed-results-15).
- llama.cpp and Ollama results may not match a live server. See the [known fidelity limits](../../docs/DESIGN.md#known-fidelity-limits).

## How it was made

Each engine ran in the environment that its script in [`scripts/engines/`](../../scripts/engines) builds:

```sh
uv run canitoolcall run --engine "$engine" --jobs 2 --observed all --env HF_HUB_OFFLINE=1
```

The corpus was replayed twice. Every case had the same status both times. Only on Ollama did the parses differ: its template parser returns argument keys in varying order, which also changes one failure text. On vLLM, nine cases record a different `prompt_tail`, which depends on the replay order and did not change their parse. `--observed all` also keeps the parses of passing cases, as the nightly does. See each report's `engine.commit`, `engine.details` and `run` for revisions, dependency versions and the UTC times.

## Verify and render offline

From the repository root, check the [SHA-256 hashes](SHA256SUMS) of the uncompressed reports, validate them against the checkout and render the matrix. If the corpus has changed since, validate in a checkout of the source commit.

```sh
snapshot=results/2027-01-01
(
  set -e
  cd "$snapshot"
  for report in *.json.gz; do
    gzip -dc "$report" | shasum -a 256 | sed "s|  -$|  ${report%.gz}|"
  done | LC_ALL=C sort -k2 | diff - SHA256SUMS
)
uv run --offline python scripts/validate_nightly.py --results "$snapshot" --predates vllm_rust
uv run --offline canitoolcall matrix --results "$snapshot" --out site/_build
```

`--predates vllm_rust` tells the validator that this snapshot has no vLLM Rust report.
