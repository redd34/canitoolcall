# Compare two engine versions before you upgrade

`canitoolcall compare BASE HEAD` answers one question: which tool-call and reasoning cases parse differently after the change? It reads two results files, so the comparison itself needs no engine, network or GPU.

## Check an upgrade

You need a results file for the version you run now and one for the version you are moving to. This example uses a committed snapshot as the first and replays the pinned vLLM as the second:

```sh
bash scripts/engines/vllm.sh
uv run canitoolcall run --engine vllm --family kimi --out results/upgrade
uv run canitoolcall compare results/2027-01-01 results/upgrade --engine vllm --model moonshotai/Kimi-K3
```

Today the snapshot and the pin are both vLLM 0.36.0, so this shows no change until the pin moves.

`run` exits 1 when any fixture fails, which is normal here. Omit `--family` to replay the whole corpus.

**Keep the results file each time you upgrade.** It is the baseline for the next upgrade. The dated directories under [`results/`](../results) hold our own runs.

The site publishes a results file for each engine, but only at the current pin. Older versions are only in `results/`. `compare` reads files and directories, not URLs, so download what you need first:

```sh
curl -fLO https://raw.githubusercontent.com/redd34/canitoolcall/main/results/2027-01-01/vllm-0.36.0.json.gz
curl -fLO https://redd34.github.io/canitoolcall/data/vllm-0.36.0.json   # use the version the site lists
uv run canitoolcall compare vllm-0.36.0.json.gz vllm-0.36.0.json
```

This works while both files were made from the same fixtures. Otherwise `compare` normally refuses.

Avoid replaying an old engine version with a new checkout. Each adapter follows the internals of the version it pins. For example, the adapter for vLLM 0.35.0 stops with a harness error on every Kimi K3 fixture under 0.34.0, and `compare` then refuses to answer. Use the canitoolcall revision that pinned the old version. The fixtures must be the same in both revisions.

## Read the answer

This output is from another comparison. The commands above do not reproduce it.

```text
vllm 0.34.0 -> 0.36.0: 2 regressed, 1 fixed
  25 fixtures compared, 25 with a parser verdict in both runs

regressed (2): passed before and fails now, in at least one mode
  kimi/k3-truncated-inside-argument  [Recovery · truncated]
    non-streaming still pass; streaming pass -> fail
    expected_error: returned 1 tool call(s) ['get_weather'] for max_tokens hit inside the first <argument> element.
```

This is a real change ([vllm#67021](https://github.com/vllm-project/vllm/pull/67021)): since 0.35.0, vLLM streams Kimi K3 arguments as they arrive, so a call cut off by `max_tokens` reaches a streaming client with unfinished JSON. The label in brackets is the scenario. Whether a truncated call matters to you depends on how your client handles `finish_reason: "length"`.

| Kind | Meaning | Fails the default gate |
|---|---|---|
| `regressed` | Passed before and fails now, streaming or non-streaming | yes |
| `lost` | Had a verdict before and is `unsupported` now | yes |
| `weaker` | Same overall outcome with a worse result in some mode, such as `pass` to `soft_pass` | no |
| `fixed` | Failed before and passes now | no |
| `improved` | Same overall outcome with a better result in some mode | no |
| `gained` | Was `unsupported` before and has a verdict now, which can be a failure | no |

Each mode is judged by the checks of its own parses. A fixture that already failed in one mode counts as `regressed` if the other mode passed before and fails now, even if the first mode is fixed at the same time.

Two checks, `stream_equals_nonstream` and `split_invariance`, compare parses with each other and cannot say which one is wrong. They still count toward the overall outcome. The text output shows them as `cross-mode` only when neither mode changed by itself. `--json` always lists them under `modes`.

## Use it as a gate

| Exit code | Meaning |
|---|---|
| 0 | Nothing regressed and no verdict was lost |
| 1 | At least one did. `--fail-on any` also exits 1 on every other change, and `--fail-on never` only reports |
| 2 | The runs cannot be compared, or a file is not usable |

- `--model REPO` keeps the fixtures that list one model. `direct` evidence was replayed as that model; `shared` evidence comes from another model with the same format.
- `--family SLUG` and `--engine ENGINE` narrow the comparison. All three can be repeated.
- `--json` prints the same facts for scripts.
- `BASE` and `HEAD` can be directories holding several engines. Runs are then paired by engine, and an engine missing from HEAD is an error unless `--engine` leaves it out. An engine that is only in HEAD has no baseline and is not compared.

## What it refuses, and what it cannot tell you

It exits 2 instead of guessing when the fixtures, strategies, checks or normalization differ, when a harness error leaves a verdict unknown, when a streaming strategy that counts toward the verdict was skipped for a case in one run only, or when no selected case has a verdict. Fixtures present in only one run are counted and not compared.

If the engine version is the same on both sides, a change comes from this suite, its adapter or the environment. The output says so. It also says when the two runs may have used different canitoolcall code.

This is offline parser replay. Exit 0 means none of the compared fixtures got worse. It does not cover your chat template, sampling, guided decoding or server settings. Follow it with a [live probe](probe.md) of the upgraded server.
