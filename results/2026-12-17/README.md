# Six-engine snapshot, December 17, 2026

These are the six `results-*` artifacts from [scheduled run 50025822345](https://github.com/redd34/canitoolcall/actions/runs/50025822345), attempt 1. The six engine jobs, site validation, build and Pages deployment succeeded. Source [381a644482f1624318177b651e0b2da15aaf7a5f](https://github.com/redd34/canitoolcall/tree/381a644482f1624318177b651e0b2da15aaf7a5f) predates the new landing page. Every replay ran on Ubuntu 24.04, `linux-x86_64`, with the same 588 fixtures.

Fixture digest `2b2794c9d8872801342f465388cef8aa58469b3dfb5153116ccdd2f48f72aec1`. The nightly validator counted 514 failed cases and zero harness errors. Unsupported cases have no parser verdict. Failure counts include differences in recovery and truncation policy. Root-cause triage for this snapshot remains open.

<!-- BEGIN generated:snapshot-table (uv run python scripts/coverage_facts.py) -->
| Engine | Pin | Python | Pass | Soft pass | Fail | Error | Unsupported |
|---|---|---|---:|---:|---:|---:|---:|
| llamacpp | a25c9865 | 3.12.16 | 321 | 67 | 141 | 0 | 59 |
| mlx_lm | 0.32.2 | 3.12.16 | 187 | 73 | 37 | 0 | 291 |
| ollama | 7af39318 | 3.12.3 | 243 | 31 | 32 | 0 | 282 |
| sglang | 1.0.0 | 3.12.16 | 310 | 94 | 152 | 0 | 32 |
| transformers | 5.27.1 | 3.12.16 | 34 | 27 | 14 | 0 | 513 |
| vllm | 0.34.0 | 3.12.16 | 346 | 102 | 138 | 0 | 2 |
<!-- END generated:snapshot-table -->

**Note, 2026-12-22: how far the November triage carries over.** We matched the 514 failures to the [November triage](../2026-11-15/triage.jsonl) by engine and fixture. This is not a new triage: November ran older versions of vLLM, SGLang and transformers.

| Failures | Count |
|---|---:|
| Have a November finding, and fail in exactly the same way | 358 |
| Have a November finding, but fail differently (SGLang 35, vLLM 8) | 43 |
| Have no November finding | 113 |

The 113 are 67 new fixtures, 37 mlx-lm cases (November did not run mlx-lm), 7 cases that were unsupported and 2 that passed. Of the 401 with a finding, 13 were still untriaged in November (llama.cpp 7, Ollama 6).

Some llama.cpp and Ollama failures may not match what a live server returns. See the [known fidelity limits](../../docs/DESIGN.md#known-fidelity-limits).

See each report's `engine.commit` for the full source revision when available, `engine.details` for dependency and harness pins, and `run` for the UTC interval, strategies and platform. The reports are gzip-compressed without timestamps. Each decompressed file was compared byte for byte with its original artifact.

## Verify and render offline

From the repository root with dependencies installed, verify the uncompressed [SHA-256 hashes](SHA256SUMS) and render the matrix. The validator also checks fixture identities and the digest against the checkout. If the corpus has since changed, run that step against the linked source revision with an absolute results path.

```sh
snapshot=results/2026-12-17
(
  set -e
  cd "$snapshot"
  for report in *.json.gz; do
    gzip -dc "$report" | shasum -a 256 | sed "s|  -$|  ${report%.gz}|"
  done | LC_ALL=C sort -k2 | diff - SHA256SUMS
)
uv run --offline python scripts/validate_nightly.py --results "$snapshot"
uv run --offline canitoolcall matrix --results "$snapshot" --out site/_build
```

While GitHub retains the artifacts, compare them directly in a fresh directory.

```sh
set -e
originals=$(mktemp -d)
gh run download 50025822345 -R redd34/canitoolcall --pattern 'results-*' --dir "$originals"
for report in results/2026-12-17/*.json.gz; do
  file=$(basename "$report" .gz)
  gzip -dc "$report" | cmp - "$originals/results-${file%%-*}/$file"
done
```

## Repeat a replay

In a separate checkout of the source revision above, follow the [pinned nightly workflow](https://github.com/redd34/canitoolcall/blob/381a644482f1624318177b651e0b2da15aaf7a5f/.github/workflows/nightly.yml). Each engine used a separate job. Substitute the engine name from the table. Setup and prefetch download dependencies and tokenizer data. Ollama also needs the workflow's Go toolchain and vocab-only GGUF preparation.

```sh
engine=sglang
uv sync --frozen
bash "scripts/engines/$engine.sh"
if [ "$engine" = ollama ]; then bash scripts/engines/llamacpp.sh --no-harness; fi
uv run --no-project --with huggingface-hub==1.33.0 python scripts/engines/prefetch_hf.py
uv run canitoolcall run --engine "$engine" --out nightly-results --env HF_HUB_OFFLINE=1
```

Exit 1 denotes conformance failures. Exit 2 denotes a usage or harness problem. Compare verdicts and fixture digests across replays. A fresh run has new timestamps and timings.
