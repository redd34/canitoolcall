# Publishing a release

A maintainer does every step by hand, in this order:

1. [Prepare the release commit](#1-prepare-the-release-commit): version, changelog, release notes.
2. [Candidate rehearsal](#candidate-rehearsal) on that one commit.
3. [Merge and tag](#3-merge-and-tag).
4. [Run the release workflow and verify PyPI](#4-run-the-release-workflow-and-verify-pypi).
5. [Create the GitHub release](#5-create-the-github-release).
6. [Update the GitHub Action](#6-update-the-github-action): re-run the self-test, then move `v0`.
7. [Check Pages](#7-check-pages).
8. [Submit to the MCP Registry](#8-submit-to-the-mcp-registry), only after PyPI is verified.
9. [After the release](#9-after-the-release).

What can be undone, and what cannot, is in [Rollback](#rollback). Repository and PyPI settings are in [One-time setup](#one-time-setup).

Set two shell variables first. Every command below uses them:

```sh
VERSION=X.Y.Z   # the release
PREV=X.Y.Z      # the release before it
```

## 1. Prepare the release commit

Start a release branch from an up-to-date `main`:

```sh
git switch main && git pull --ff-only
git switch -c "release/v$VERSION"
```

Then make one commit, `release: $VERSION`, with these changes:

- **Version.** Set `__version__` in [`src/canitoolcall/__init__.py`](../src/canitoolcall/__init__.py) to `$VERSION`. Hatch reads the package version from there, so don't edit `pyproject.toml`.
- **Action default.** In [`action.yml`](../action.yml), set the `version` input's `default` to the same value. `tests/probe/test_github_action.py::test_action_default_version_is_the_package_version` fails if they differ.
- **Registry metadata.** [`docs/mcp-registry/server.json`](mcp-registry/server.json) must name `$VERSION` in three places: `version`, `packages[0].version` and the `canitoolcall[mcp]==` pin in `runtimeArguments`.
- **Text that the release makes stale.** List lines that name the previous version, and phrases that describe a feature as not released yet. Read each hit and fix the ones that are no longer true:

  ```sh
  git grep -n -F "$PREV" -- ':!CHANGELOG.md' ':!docs/release-notes' ':!results' ':!fixtures' ':!uv.lock' ':!tests'
  git grep -n -i -E 'unreleased|until you|after this change' -- ':!CHANGELOG.md' ':!docs/release-notes' ':!docs/PUBLISHING.md' ':!results' ':!fixtures' ':!uv.lock' ':!tests'
  ```

- **Templates.** List the template files that changed on Hugging Face after our pin: `uv run --no-project --with huggingface-hub==1.33.0 python scripts/check_template_drift.py`. A change is not an error. Render the affected fixtures at the new revision, and note the outcome in [the format index](formats/README.md#templates-that-changed-after-our-pin).

- **Changelog.** In [`CHANGELOG.md`](../CHANGELOG.md), rename `## [Unreleased]` to `## [$VERSION] - YYYY-MM-DD` and put a new, empty `## [Unreleased]` above it. Under the new heading, add a short summary that ends with a "Release notes:" link to the new file.
- **Release notes.** Write `docs/release-notes/v$VERSION.md`, starting with `# CanIToolCall v$VERSION`. This file becomes the body of the GitHub release, so use absolute `https://github.com/redd34/canitoolcall/...` links. The changelog anchor has no dots in the version: 0.4.0 is `CHANGELOG.md#040---2026-12-21`.

Run the checks that CI and the release workflow run, then commit. `check_release.py` fails if the action default, `server.json`, the newest changelog heading or the release notes don't match `__version__`:

```sh
uv run python scripts/check_release.py   # prints "ready: ..."
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts && uv run mypy
uv run canitoolcall validate
uv run pytest -q
git add -u && git add "docs/release-notes/v$VERSION.md"
git commit -m "release: $VERSION"
```

## Candidate rehearsal

Run `bash scripts/check_candidate.sh` on the release commit, with no uncommitted changes to tracked files (the script refuses otherwise).
It works on an export of the commit in a temporary directory and publishes nothing. It runs:

- the local suite, including the [loopback Action pilot](github-action.md#loopback-pilot), and lint for `examples/` as well as the directories CI lints
- the January 1, 2027 snapshot check, the package build and Twine's strict check
- the core wheel, installed outside the checkout, then the MCP extra with the [eleven stdio checks](agent-clients.md#eleven-checks)

It is also the dependable macOS check: GitHub often has no macOS runner for the one `ci` starts on release branches. Ruff, mypy and pytest come from `uv.lock`. Twine and the build tools come from [`scripts/build-constraints.txt`](../scripts/build-constraints.txt), as in `ci` and the release workflow. Those two also install the uv version named there. The script uses your own uv.

It ends with `Candidate checks passed for <SHA>`. Set `UV_OFFLINE=1` if the dependencies and Twine are cached.

Then run the Registry [metadata and wheel check](mcp-registry.md#check-a-candidate-locally) on the same commit. It needs the network once, for the Registry schema. It fails on a commit whose version differs from `server.json`.

In the release review, record the SHA, package version, test counts, skips, CI links and anything deferred.
Don't publish until every release-blocking item in [WISHLIST.md](../WISHLIST.md) passes on this commit.
A rehearsal of a commit that still carries the previous version does not count.

Some assertions depend on the January 1, 2027 snapshot's fixture digest. If the corpus has changed, refresh the reference data and review the expected cases first.

## 3. Merge and tag

Open a pull request from `release/v$VERSION` and merge it once the required checks pass (`lint + types`, `build + twine check` and `pytest (py3.12, ubuntu-24.04)`).

The `action-selftest` run on the merge commit is expected to fail at the step "passing server, default (released) version". On `main` that step installs the `version` default from PyPI, which has no `$VERSION` yet. You re-run it in step 6.

Check that the merge commit has the tree you rehearsed:

```sh
git switch main && git pull --ff-only
git diff --stat <rehearsed SHA> HEAD   # must print nothing
```

If it prints anything, `main` moved: rehearse `HEAD` again before tagging. Then push an annotated tag, and only the tag:

```sh
git tag -a "v$VERSION" -m "CanIToolCall v$VERSION"
git push origin "v$VERSION"
git ls-remote --tags origin "v$VERSION"
```

Pushing a tag starts no workflow.

## 4. Run the release workflow and verify PyPI

Dispatch [`release.yml`](../.github/workflows/release.yml) on the tag, then follow the run:

```sh
gh workflow run release.yml --repo redd34/canitoolcall --ref "v$VERSION"
gh run list --repo redd34/canitoolcall --workflow release.yml --limit 1
gh run watch <run id> --repo redd34/canitoolcall
```

The web route is **Actions → release → Run workflow**, with the tag picked in "Use workflow from".

The workflow has two jobs:

- **`test + build`** runs only on a `refs/tags/v*` ref. It repeats the checks from step 1, builds the packages, and fails if the tag does not match `__version__`. Then it runs Twine's strict check and smoke-tests the wheel in a clean Python 3.12 environment.
- **`publish to PyPI`** waits for an approval from `redd34` in the `pypi` environment. Approve it on the run page (**Review deployments**). It uploads through trusted publishing (OIDC), so no token is stored anywhere.

When the run has succeeded, check the published files and metadata:

```sh
curl -fsS "https://pypi.org/pypi/canitoolcall/$VERSION/json" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d["info"]["version"], sorted(u["filename"] for u in d["urls"]))
print("mcp-name marker:", "<!-- mcp-name: io.github.redd34/canitoolcall -->" in d["info"]["description"])
'
uvx --refresh "canitoolcall@$VERSION" --version
uvx "canitoolcall@$VERSION" validate
uvx "canitoolcall@$VERSION" probe --help
uvx --with "canitoolcall[mcp]==$VERSION" "canitoolcall@$VERSION" mcp --help   # lists --lookup-only
```

Expect the version, one `.tar.gz` and one `-py3-none-any.whl`, and `mcp-name marker: True`. Then open <https://pypi.org/project/canitoolcall/> and check that the README renders and its links point at GitHub.

## 5. Create the GitHub release

```sh
gh release create "v$VERSION" --repo redd34/canitoolcall --verify-tag \
  --title "CanIToolCall v$VERSION" --notes-file "docs/release-notes/v$VERSION.md"
gh release view "v$VERSION" --repo redd34/canitoolcall
```

Attach nothing. PyPI has the packages. The new release becomes "Latest".

## 6. Update the GitHub Action

First re-run the self-test that failed in step 3. It now installs `$VERSION` from PyPI:

```sh
gh run list --repo redd34/canitoolcall --workflow action-selftest.yml --branch main --limit 1
gh run rerun <run id> --repo redd34/canitoolcall --failed
```

Then move the major tag. **This is the moment Action changes reach users of `redd34/canitoolcall@v0`.** The `action.yml` at that tag also decides which CLI version they install. Users who pin `@v$VERSION` or a commit SHA are not affected.

Move it only after step 4, because the moved Action installs `canitoolcall==$VERSION` from PyPI:

```sh
git fetch origin --tags --force
git tag -fa v0 -m "Moving major tag for the GitHub Action (latest 0.x release: v$VERSION)" "v$VERSION^{commit}"
git push --force origin refs/tags/v0
git ls-remote --tags origin v0 "v$VERSION"   # v0^{} and v$VERSION^{} must show the same SHA
```

`^{commit}` makes `v0` point at the commit, not at the `v$VERSION` tag object. Anyone who fetched the old `v0` needs `git fetch --tags --force` to see the move.

## 7. Check Pages

A release does not deploy the site. [`nightly.yml`](../.github/workflows/nightly.yml) does, from `main`, and only when every engine's report is valid, no status changed [without an explanation](#unexplained-status-changes) and the site builds. So the site shows the new code after the first nightly that follows the merge.

The nightly is scheduled for 03:17 UTC, but GitHub often starts it hours later. Over the 85 scheduled runs up to 2026-12-21, the median start was 10:38 UTC. The slowest appears to have started about 23 hours late, at 02:25 UTC the next day. To publish sooner, dispatch it:

```sh
gh workflow run nightly.yml --repo redd34/canitoolcall --ref main
```

Then check that the run's `deploy to GitHub Pages` job succeeded, that <https://redd34.github.io/canitoolcall/> loads, and that the published matrix reports the new version:

```sh
curl -fsS https://redd34.github.io/canitoolcall/matrix.json | python3 -c 'import json, sys; d = json.load(sys.stdin); print(d["canitoolcall_version"], d["schema_version"])'
uvx "canitoolcall@$VERSION" lookup google/gemma-4-31B-it --engine sglang   # reads the published matrix
```

After an engine version changed, also open a page of the old version, such as `cells/vllm/0.34.0/gemma4.html`. `404.html` should link to the listed version.

If a nightly stops, see [Troubleshoot a stopped nightly](#troubleshoot-a-stopped-nightly).

## 8. Submit to the MCP Registry

Only do this after step 4 shows the package and its README marker on PyPI. The Registry checks for that marker, and a submitted version cannot be changed.

Repeat the eleven stdio checks with the released package, from a checkout of the tag:

```sh
(
set -e
work=$(mktemp -d)
uv venv --python 3.12 "$work/venv"
uv pip install --python "$work/venv/bin/python" "canitoolcall[mcp]==$VERSION"
"$work/venv/bin/canitoolcall" matrix --results results/2027-01-01 --out "$work/site"
"$work/venv/bin/python" scripts/check_agent_clients.py --matrix "$work/site/matrix.json"
)
```

Then submit with the Registry's `mcp-publisher` CLI, logged in to GitHub as `redd34` (the `io.github.redd34/` namespace needs that account):

```sh
brew install mcp-publisher            # or a release binary; see the quickstart
mcp-publisher login github
cd docs/mcp-registry && mcp-publisher validate && mcp-publisher publish
curl -fsS "https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.redd34/canitoolcall"
```

The last command must list the server at `$VERSION`. It is the only one of the four confirmed here. Version 0.4.0 was published on 2026-12-22, but nobody recorded the exact commands. The first three come from the Registry [quickstart](https://modelcontextprotocol.io/registry/quickstart) as read on 2026-12-21. The Registry is in preview, so read the quickstart again, and write down here what worked. [MCP Registry entry](mcp-registry.md) has the background.

## 9. After the release

- Leave `__version__` and the `action.yml` default at `$VERSION` until the next release commit. Don't bump to a `.dev0` version. A test requires the two to match, and `action-selftest` on `main` installs that version from PyPI.
- Update the version and date in the first paragraph of [`docs/mcp-registry.md`](mcp-registry.md).
- Remove finished rows from `WISHLIST.md` and add their IDs to its "Retired IDs".
- After committing a new snapshot, run `uv run python scripts/coverage_facts.py`. It rewrites [`docs/coverage-facts.json`](coverage-facts.json) and the generated results tables in `README.md` and the snapshot's `README.md` (copy the `generated:snapshot-table` markers from the previous snapshot's README first). Then it lists each hand-written count, date, pin or link that no longer matches, for you to fix. `--check` changes nothing, and `tests/core/test_coverage_facts.py` runs the same check. Older snapshot READMEs and release notes are historical and stay as written.

## Rollback

| What | Can be undone | How |
|---|---|---|
| Release commit and branch, before the tag is pushed | Yes | Fix on the branch and rehearse again. |
| Tag, before anything reached PyPI | Yes | First check that `https://pypi.org/pypi/canitoolcall/$VERSION/json` returns 404. Then `git push origin ":refs/tags/v$VERSION"` ([turn the tag rule off](#release-tags-cannot-move) for this) and `git tag -d "v$VERSION"`, fix on `main`, and tag again. |
| Release workflow that failed before upload | Yes | Fix and dispatch again. If only the `publish` job failed and PyPI has no file for `$VERSION`, `gh run rerun <run id> --failed` re-runs it with the same build. |
| A version on PyPI | Only partly | A file name can never be uploaded again, even after deletion. Yank the version on PyPI (project **Manage → Releases**, the version's **Options → Yank**, with a reason). Resolvers then skip it unless it is pinned exactly with `==`. Fix forward with a patch release, as 0.1.1 did for 0.1.0. Don't move or delete the `v$VERSION` tag after upload: it records what PyPI got. |
| GitHub release | Yes | `gh release edit "v$VERSION" ...` or `gh release delete "v$VERSION" --yes` (this keeps the tag). |
| `v0` Action tag | Yes, for future runs | Point it back at the previous release: `git tag -fa v0 -m "Moving major tag for the GitHub Action (latest 0.x release: v$PREV)" "v$PREV^{commit}"` and `git push --force origin refs/tags/v0`. Jobs that ran in between used the new Action. Do this if you yank a version too, because the Action pins it exactly and would still install it. |
| Pages | Yes | A failed nightly never deploys, so the previous site stays. To remove a bad deployment, revert the cause on `main` and dispatch `nightly.yml`. If the engine pin stays the same, the way back is a status change too, so [acknowledge it](#unexplained-status-changes) in the revert. |
| MCP Registry entry | Only partly | A version's metadata cannot be changed after publication and is never fully removed. `mcp-publisher status --status deleted --message "<reason>" io.github.redd34/canitoolcall $VERSION` hides it, and `--status active` restores it (Registry [FAQ](https://modelcontextprotocol.io/registry/faq); not tried for this project). A correction needs a new version, and so a new PyPI release, because `server.json` pins the package version. |

## One-time setup

This was done for v0.1.0 and still holds. Checked with `gh api` on 2026-12-22, except PyPI, which GitHub cannot show.

- **PyPI trusted publisher** (used by every release so far):

  | Field | Value |
  |---|---|
  | PyPI project name | `canitoolcall` |
  | Owner | `redd34` |
  | Repository | `canitoolcall` |
  | Workflow | `release.yml` |
  | Environment | `pypi` |

- **Environment `pypi`:** required reviewer `redd34`, deployments only from tags matching `v*`.
- **Pages:** the source is **GitHub Actions**. The first deploy created the `github-pages` environment.
- **Branch protection on `main`:** requires `lint + types`, `build + twine check` and `pytest (py3.12, ubuntu-24.04)`.
- **Private vulnerability reporting** is enabled. `SECURITY.md` relies on it.
- **Release tags:** not set up yet, see [below](#release-tags-cannot-move).
- **Placeholders.** `scripts/check_release.py` refuses a release while the owner, Code of Conduct contact or security policy placeholders remain, or a project URL is missing from `pyproject.toml`.

### Release tags cannot move

**To do, by the maintainer.** On 2027-01-01 the repository had no rulesets, so a release tag could still be moved or deleted, and with it what users of `redd34/canitoolcall@vX.Y.Z` run. The steps below follow GitHub's documentation and have not been tried here.

1. Open **Settings → Rules → Rulesets → New ruleset → New tag ruleset**.
2. Name it `release tags` and set the enforcement status to **Active**. Leave the bypass list empty: a bypass for `redd34` would switch the rule off for the only person who pushes tags.
3. Under **Target tags**, add the inclusion pattern `v*.*.*`. It covers every release tag, old and new. `v0` does not match, so step 6 can still move it.
4. Under **Tag protections**, select **Restrict updates** and **Restrict deletions**, and nothing else. **Restrict creations** would block new releases.
5. Create it, then check it:

   ```sh
   gh api repos/redd34/canitoolcall/rulesets --jq '.[] | [.id, .name, .target, .enforcement]'
   ```

The same with one command instead of steps 1 to 4:

```sh
gh api --method POST repos/redd34/canitoolcall/rulesets --input - <<'JSON'
{"name": "release tags", "target": "tag", "enforcement": "active",
 "conditions": {"ref_name": {"include": ["refs/tags/v*.*.*"], "exclude": []}},
 "rules": [{"type": "update"}, {"type": "deletion"}]}
JSON
```

To delete a tag before anything reached PyPI (see [Rollback](#rollback)), set the ruleset to **Disabled**, delete the tag, and set it back to **Active**.

## Troubleshoot a stopped nightly

A failed engine job, an incomplete report, an [unexplained status change](#unexplained-status-changes) or a failed site build stops the Pages deployment of the [nightly workflow](../.github/workflows/nightly.yml). The public matrix, badges and timestamps then stay at the last successful deployment. Parser failures count as results and stop nothing.

Read the job summaries for the failed stage, then that job's log. The `results-*` artifacts stay available for 90 days, including reports from failed replays.

The Ollama setup script downloads library Go templates from `registry.ollama.ai` by digest. If they are not in the workflow cache and the registry no longer has one, the Ollama job fails. Then update the table with `scripts/engines/ollama_routes.py` and review what changed.

Each engine job also runs that engine's `@pytest.mark.engine` tests after the replay. The job summary shows how many ran, passed, failed and were skipped, and the artifact holds the counts in `engine-tests/<engine>.json`. The job fails, and nothing is published that night, if a test fails, if one is skipped (a file it needs is missing) or if none ran (the selection or the skip logic is broken). To reproduce one, run the engine's setup script and then `HF_HUB_OFFLINE=1 uv run pytest -q --engine <engine>`.

For an offline dry run, unpack one run's report files into an empty `nightly-results/` and check out the same revision. Add `--skip mlx_lm` to the validator only if that run supplied `mlx_lm.setup-exit` containing `3`.

```sh
out=$(mktemp -d)
uv run python scripts/validate_nightly.py --results nightly-results &&
  uv run canitoolcall matrix --results nightly-results --out "$out"
```

Repeat with one required report left out. Validation must fail before rendering and leave the build in `$out` untouched.

### Unexplained status changes

The site job compares each report with the results files the live site was built from, fixture by fixture. It compares the status the matrix shows, so synthetic chunkings don't count. It does not compare the counts per check, so a run that lost some of its checks can pass. The job summary lists the result.

| Case | Effect |
|---|---|
| Same engine pin (name, version and commit), a fixture's status changed in any direction | **Blocks**, unless acknowledged. This holds even if other fixtures were added or edited. |
| No fixture passes in a report, at any pin | **Blocks**. Nothing can acknowledge it. |
| Engine pin changed, and a fixture went from `pass` or `soft_pass` to `unsupported` | **Blocks**, unless acknowledged for the new pin. It usually means that the adapter no longer fits the engine. |
| Engine pin changed, any other status change | Listed, nothing blocks. Read them, because a report in which passing fixtures now fail is published too. A report from any version other than the one its adapter pins is refused. |
| Fixture only in one of the two runs, or an engine that was not published before | Listed, nothing blocks. |
| `mlx_lm` skipped because its setup reported an unavailable platform | Listed, nothing blocks. Its column goes away, and its next report has nothing to be compared with. |
| The published results cannot be downloaded or verified | **Blocks**. Nothing is published. |

At an unchanged pin, a changed status means that an adapter, a check, a fixture or a dependency changed, or that something broke. Find out which before you acknowledge it.

**To acknowledge a change,** add the lines from the end of the job summary to [`scripts/acknowledged_changes.jsonl`](../scripts/acknowledged_changes.jsonl), and fill in `reason` and `link` (the PR or issue that explains it). Empty ones are refused. Each line looks like this:

```json
{"engine": "mlx_lm", "version": "0.32.2", "commit": "93e6d4a6447b3080861985947f0820e76fcb957d", "from": "unsupported", "to": "pass", "fixtures": ["nemotron/v35-no-call"], "reason": "The adapter now maps Nemotron", "link": "https://github.com/redd34/canitoolcall/commit/924e6f3"}
```

An entry covers only that pin, those fixtures and that change. An invalid entry blocks. An entry that matches nothing is only noted: remove it once its change is published, because a leftover entry also accepts the same change if it happens again at that pin. Remove a fixture's entries when you delete the fixture.

**To see the entries before merging,** compare your own report with the live site. One engine is enough: the command then also fails for the missing reports, but still prints the entries. Nightly results come from Linux x86_64, so another platform can differ.

```sh
mine=$(mktemp -d); published=$(mktemp -d)
uv run canitoolcall run --engine <engine> --out "$mine" --env HF_HUB_OFFLINE=1
uv run python scripts/carry_forward.py --site https://redd34.github.io/canitoolcall/ --out "$published"
uv run python scripts/validate_nightly.py --results "$mine" --previous "$published"
```

**To recover when the published results cannot be used,** first re-run the failed jobs, in case the download failed. If only the site job failed, this keeps the engine reports and repeats only the site job and the deployment:

```sh
gh run rerun <run id> --repo redd34/canitoolcall --failed
```

That does not help if the site was never deployed or was deleted, if `carry_forward.py` refuses its files, or if the summary says `cannot check status changes` and names a published results file (for example after a change to the results schema). Then a maintainer can publish one night without the comparison:

```sh
gh workflow run nightly.yml --repo redd34/canitoolcall --ref main -f skip_comparison=true
```

Read that run's results yourself, because they become what the next night is compared with. Don't use this to get past a blocked change. The job summary says that nothing was compared. Scheduled runs always compare.

**Forks** don't compare, because this project's site is not theirs. Their job summary says so. All other checks still apply. The workflow recognizes this project by its repository name. If the project is renamed or moved, update that name and the site URLs in `nightly.yml` together, or every night publishes without the comparison.

### Freshness and failed attempts

The site and `matrix.json` (1.4) show when each engine was last tested. They mark it `stale` once that is more than 72 hours before the build, or `unavailable` without evidence. `lookup` recomputes the status against the current time, so a site that stopped deploying still reads as stale.

They do not show a failed *attempt*. The scripts for that exist, but the workflow does not use them this way: that would change the deployment gate, which needs a maintainer's decision. The proposal for the site job:

1. Always run `validate_nightly.py --attempt-out attempt.json`.
2. On a complete night, build from the new reports with `--attempts attempt.json`.
3. On any other night, fetch the results files behind the live site with `scripts/carry_forward.py`, which refuses anything that is not byte for byte the published run. Rebuild from them with the attempt record, deploy that, and still fail the run.

New results are never published from an incomplete night, and the last tested times cannot move.

Dry run of both paths, offline, from the repository root (`nightly-results/` as above):

```sh
out=$(mktemp -d); prev=$(mktemp -d)
# Complete night: every report validates and is published.
uv run python scripts/validate_nightly.py --results nightly-results --attempt-out "$out/attempt.json" &&
  uv run canitoolcall matrix --results nightly-results --attempts "$out/attempt.json" --out "$out/site"
# Incomplete night (a report removed from nightly-results): validation fails, but still writes the attempt.
uv run python scripts/validate_nightly.py --results nightly-results --attempt-out "$out/attempt.json" ||
  { uv run python scripts/carry_forward.py --site "$out/site" --out "$prev/results" &&
    uv run canitoolcall matrix --results "$prev/results" --attempts "$out/attempt.json" --out "$prev/site"; }
```

In the second build, `freshness.engines` keeps every `last_tested_at` from
the first and shows the newer `last_attempted_at` with `failed` or `withheld`.
