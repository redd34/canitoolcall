# Verify upstream fix PRs

`scripts/verify_upstream_pr.py` replays the fixtures at an engine PR's base and head commits and prints what changed. Use it to check whether an upstream fix works before or after it merges.

| Engine | What is replayed |
|---|---|
| vLLM, SGLang, transformers | **Hybrid:** the pinned release plus the PR's changed Python files |
| Ollama, llama.cpp | Two complete source builds, one at each commit |

mlx-lm is not supported. You need the GitHub CLI (`gh`), signed in, to read the PR.

**The script runs code from the PR, and for compiled engines it also builds it.** Read the source first. For code you do not trust, use a disposable, low-privilege container or VM without personal credentials. Temporary directories and process cleanup are not a sandbox.

## Read the result

`fixtures replayed` counts every selected fixture. `(N unsupported)` counts those that were not tested at the head commit, for one of the [unsupported reasons](../spec/README.md#unsupported-reason-codes). The real denominator is replayed minus unsupported. Give both numbers and both SHAs when you report.

| Exit | Meaning |
|---|---|
| 0 | A complete comparison with no regression |
| 1 | At least one fixture went from `pass` or `soft_pass` to `fail`, overall or in one mode. A Python traceback also exits 1, for example when `gh` cannot read the PR of a Python engine. That is not a regression |
| 2 | Bad arguments, or a Python-engine PR that changes no Python file of the engine package |
| 3 | No reliable comparison. This says nothing about the PR |
| 130, 143 | Interrupted by Ctrl-C or SIGTERM |

Streaming and non-streaming are judged separately. A fixture that already failed when streaming is a regression if it now fails without streaming too, and the other way round. Its line then reads `fail -> fail` with the mode in brackets:

```text
  gemma4/vllm-multiple-arguments-cut-before-outer-close: fail -> fail (non-streaming pass -> fail)
```

A mode is judged by the checks of its own parses. `stream_equals_nonstream` and `split_invariance` compare parses with each other, so they count only toward the overall status. Synthetic strategies never count.

A fix is an overall change from `fail` to `pass` or `soft_pass`. Everything else is an other change, for example `pass` to `soft_pass`, or a fixture that is fixed in one mode and still fails in the other. In the JSON report, `changed` has the overall statuses and `changed_modes` the modes that changed.

Older reports have no `changed_modes` and compared only the overall status, so `regressed: 0` in them does not rule out a regression in one mode of a fixture that already failed.

Both routes share `scripts/replay_report.py`, which lists the requested fixture IDs before either side runs. Exit 3 follows if:

- a case is missing, unexpected, malformed or duplicated on either side
- a case or check has status `error`, or a `harness_error` is recorded
- a fixture is supported on one side only (the message lists the IDs and statuses)
- every selected fixture is unsupported

Put the diagnostic in the tracking issue when a comparison stops.

The base side is the PR's base branch commit as GitHub reports it, not the merge base. If the PR branch is behind its base, unrelated commits on the base branch can show up as differences. Check this before you call something a regression.

A comparison covers the selected families only. It says nothing about other models, server settings or sampled model behaviour.

## Python engines (vLLM, SGLang, transformers)

```sh
bash scripts/engines/sglang.sh
uv run python scripts/verify_upstream_pr.py --engine sglang --pr 41319 --family gemma4 --json report.json
```

The script copies the pinned package to a temporary directory for each side, overlays the PR's Python files as they are at that commit, and replays with the copy first on the import path. Say "hybrid" when you report the result: it is not a build of the PR's whole tree, and a PR that needs other unreleased changes can fail to import.

Example output, run on 2026-09-27 with the SGLang pin of that time. The corpus and the pin have changed since, so expect other totals:

```text
sgl-project/sglang#41319  base 3ed56a341 -> head 941d0d2bb
fixtures replayed: 48   fixed: 3   regressed: 0   other changes: 0
  gemma4/edge-values-key-with-space: fail -> pass
  gemma4/nested-objects-and-arrays: fail -> pass
  gemma4/numeric-arguments: fail -> pass
```

Current runs also print the unsupported count, the modes that changed and a line that starts `(hybrid build: N PR file(s) overlaid on a copy of the pinned <engine> <version>`.

- **The installed engine is never written to.** Its files are checked against their install record (the wheel `RECORD` hashes) before the run and on exit, including after Ctrl-C or SIGTERM. If they already differ, reinstall the engine with its setup script.
- **A file that cannot be downloaded stops the run** with exit 3. It is never treated as deleted.
- **Files the pin no longer has.** If the PR modifies, deletes or renames a file that the pinned engine has already moved or deleted, the run stops with exit 3 before any replay and lists every such file. Report that the PR could not be replayed on the pin, not that it changed nothing.
- **Identical replays.** If both sides replay identically although the PR's files differ, the output ends with a `note:` line and the exit code is unchanged. The selected fixtures may not reach the changed code, so report the result with that caveat.
- **`--json`** writes the comparison with `build: "hybrid"`, the pinned `version`, the `unsupported` count, and the SHA-256 of each overlaid file at base and head (`null` where the file does not exist on that side). It overwrites an existing file.
- **`--env KEY=VALUE`** sets worker variables. SGLang workers start with `CUDA_VISIBLE_DEVICES=-1`; pass another value to opt out.

## Compiled engines (Ollama, llama.cpp)

```sh
uv sync
uv run python scripts/verify_upstream_pr.py --engine ollama --pr 18663 --family glm --build-jobs 2 --json report.json
```

You need a POSIX system (WSL on Windows) with git, bash, a C++ compiler, CMake, and Go for Ollama. Build the vocabulary-only GGUFs for the selected families first with `scripts/engines/gguf_vocab.sh`. No weights or inference server are needed.

The harness sources in this checkout are written for the pinned commits. On 2026-12-22 the llama.cpp harness failed a compile check against b13598 because upstream had changed the chat parser API. Until the harness is ported, PRs based on current llama.cpp master cannot be verified.

### Isolation

- Each side gets a new temporary project with this checkout's build recipes and harness source, and its own `.engines` tree. The engine source is fetched by full SHA, and the checkout is verified before replay.
- A temporary adapter subclass declares that side's commit, so the normal adapter's pin and version check stay as they are. The pinned harness binaries are hashed before and after the run.
- Both sides read the usual vocabulary directory, or `CANITOOLCALL_GGUF_DIR`.
- Build and replay processes get an allowlisted environment, `CHILD_ENVIRONMENT_KEYS` in `scripts/verify_compiled_pr.py`. It leaves out tokens such as `GH_TOKEN`, `HF_TOKEN` and `CANITOOLCALL_API_KEY`. `HOME`, `PATH`, files on disk and the network stay accessible to the code being built. `--env` is rejected on this route.

### Time limits and cancellation

`--build-jobs` defaults to 2. `--build-timeout SECONDS` limits each side's whole build, smoke test included, and defaults to 3600. Replay has its own 900-second limit. A timed-out build returns exit 3 and names the build log. Both flags are rejected for Python engines.

Build and replay run in a private process group. On a timeout, Ctrl-C or SIGTERM, the script sends TERM to that group only, waits briefly, then sends KILL. Processes that move to another session, or a KILL of the script itself, escape this cleanup.

### Reports

- The JSON report has the source SHAs, binary SHA-256 values, the work directory, the per-fixture changes, and any diagnostic under `error`. The work directory keeps the build and replay logs, also after a failure.
- `--json` must name a new file outside `.engines`, `.venvs` and `.git`. It is never overwritten, and it appears only once fully written. The destination must support hard links.
- If a report cannot be written, the run returns exit 3 with `status: report_error` and keeps the comparison's own exit code as `operation_exit_code`. If the copy in the work directory cannot be corrected either, stderr gets the full record on a line that starts `VERIFICATION_REPORT_JSON`. Trust that line and the exit code over an older file.
