#!/usr/bin/env python3
"""Verify an upstream parser fix PR against the canitoolcall fixtures.

For each side of an upstream pull request (its base commit and its head
commit), copies the pinned engine's package into a temporary overlay
directory, applies the PR's Python files as they are at that commit, and
replays the affected fixture families with the overlay ahead of the pinned
engine on the worker's PYTHONPATH. The installed engine is never written to:
its files are checked against their install record (the wheel RECORD hashes)
before the run and again on exit, including after Ctrl-C or SIGTERM.
The result is a hybrid build (pinned release + the PR's Python files), and the
output says so.

Python engines use changed-file overlays. Ollama (Go) and llama.cpp (C++)
build complete base/head sources in separate temporary directories. Their
normal pinned builds are untouched; existing vocab-only GGUFs are reused.
Compiled builds require bash, git, Go/CMake/C++ as documented in docs/compiled-verification.md.

Usage (from the repo root, after `bash scripts/engines/<engine>.sh`):

    uv run python scripts/verify_upstream_pr.py --engine sglang --pr 41319 --family gemma4
    uv run python scripts/verify_upstream_pr.py --engine vllm --pr 58829 --family llama --json report.json

Needs the GitHub CLI (`gh`), authenticated, to read the PR. Only the PR's
changed Python files are overlaid, so a PR that depends on other unreleased
changes can fail to import. The script reports that as an error rather than
a result. A file the PR adds, deletes or renames is absent from the overlay at
the side where it does not exist; a file that cannot be downloaded is an
error. Incomplete or invalid replay reports also return exit code 3.

A file the PR modifies, deletes or renames away must also exist in the pinned
package. If it does not, the pinned engine has moved or deleted it since the
PR's base, the overlaid copy would be a file nothing imports, and base and head
would replay the same pinned code. The run stops with exit code 3 before any
download or replay and names every such file. Files the PR adds are exempt.
When both replays are identical in every case, check and observed output,
although the overlaid files differ, a note says the selected fixtures may not
reach the changed code; the exit code is unchanged.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = str(ROOT / "scripts")
for _dir in (SCRIPTS, str(ROOT / "src")):  # also when loaded by file path or without site-packages, as the tests do
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
from replay_report import Case, compare, expected_ids, print_comparison, read_cases  # noqa: E402

from canitoolcall.adapters import venv_python  # noqa: E402  (standard library only)

COMPILED_ENGINES = {"ollama", "llamacpp"}
ENGINES = {
    # engine: (GitHub repo, top-level package, path prefix of the package inside the repo)
    "vllm": ("vllm-project/vllm", "vllm", "vllm/"),
    "sglang": ("sgl-project/sglang", "sglang", "python/sglang/"),
    "transformers": ("huggingface/transformers", "transformers", "src/transformers/"),
}


class DownloadError(RuntimeError):
    """A file the PR has at a revision could not be downloaded."""


class Cancelled(BaseException):
    """SIGTERM, raised in the main thread so cleanup and the install check run."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def gh_json(*args: str) -> object:
    out = subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def gh_raw(repo: str, path: str, ref: str) -> bytes:
    r = subprocess.run(
        ["gh", "api", f"repos/{repo}/contents/{path}?ref={ref}", "-H", "Accept: application/vnd.github.raw"],
        capture_output=True,
    )
    if r.returncode != 0:
        detail = r.stderr.decode("utf-8", "replace").strip()[-500:]
        raise DownloadError(f"cannot download {path} at {ref}: {detail or f'gh exited {r.returncode}'}")
    return r.stdout


def package_root(engine: str, package: str, overlay: Path | None = None) -> Path:
    """Where the engine interpreter imports `package` from; with `overlay` first on PYTHONPATH, as the worker has it."""
    py = venv_python(ROOT / ".venvs" / engine)
    py = next(py.parent.glob("python3*"), None) or py  # no python3* in a Windows venv: Scripts/python.exe
    code = f"import importlib.util; print(list(importlib.util.find_spec({package!r}).submodule_search_locations)[0])"
    env = None
    if overlay is not None:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env["PYTHONPATH"] = str(overlay)
    out = subprocess.run([str(py), "-c", code], check=True, capture_output=True, text=True, env=env).stdout.strip()
    return Path(out)


def overlay_plan(entries: list[dict[str, str]], prefix: str) -> dict[str, tuple[bool, bool]]:
    """PR file -> (exists at base, exists at head), from GitHub's file status, for Python files in the package."""
    plan: dict[str, tuple[bool, bool]] = {}
    for f in entries:
        status = f["status"]
        if status == "renamed" and f.get("previous_filename"):
            plan[f["previous_filename"]] = (True, False)
        plan[f["filename"]] = (status not in ("added", "copied", "renamed"), status != "removed")
    return {name: sides for name, sides in plan.items() if name.startswith(prefix) and name.endswith(".py")}


def missing_in_pinned(plan: dict[str, tuple[bool, bool]], root: Path, prefix: str) -> list[str]:
    """PR files that exist at the PR's base but not in the pinned package (moved or deleted since)."""
    return [f for f, (at_base, _) in plan.items() if at_base and not (root / f[len(prefix) :]).is_file()]


def replay_view(out_dir: Path) -> list[list[object]]:
    """Each case's status, checks and observed output, to tell whether two replays differ at all."""
    (found,) = out_dir.glob("*.json")  # read_cases has checked there is exactly one
    cases = json.loads(found.read_text(encoding="utf-8"))["cases"]
    return sorted(
        ([c["fixture_id"], c["status"], c.get("checks"), c.get("observed")] for c in cases), key=lambda c: str(c[0])
    )


def install_record(root: Path, package: str) -> tuple[str, dict[Path, tuple[str, str]]]:
    """Version and RECORD hashes of the installed package's files (wheel installs and unpacked wheels have them)."""
    for dist in importlib.metadata.distributions(path=[str(root.parent)]):
        # RECORD itself, not dist.files: Python 3.12+ leaves missing files out of that.
        rows = csv.reader((dist.read_text("RECORD") or "").splitlines())
        hashed = {
            root.parent / row[0]: (row[1].partition("=")[0], row[1].partition("=")[2])
            for row in rows
            if len(row) > 1 and row[0].split("/", 1)[0] == package and "=" in row[1]
        }
        if hashed:
            return dist.version, hashed
    raise RuntimeError(f"no install record with file hashes for {package} under {root.parent}")


def changed_files(record: dict[Path, tuple[str, str]]) -> list[str]:
    """Recorded files that are missing or no longer match their recorded hash."""
    changed = []
    for path, (mode, value) in record.items():
        try:
            digest = hashlib.new(mode, path.read_bytes()).digest()
        except (OSError, ValueError):
            changed.append(str(path))
            continue
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != value:
            changed.append(str(path))
    return sorted(changed)


def replay(engine: str, families: list[str], out_dir: Path, env: list[str], overlay: Path) -> dict[str, Case]:
    cmd = ["uv", "run", "-q", "canitoolcall", "run", "--engine", engine]
    # A PR overlay keeps the pinned version string, so say it is not the release.
    cmd += ["--env", "HF_HUB_OFFLINE=1", "--out", str(out_dir), "--track", "development"]
    # `canitoolcall run` gives the worker its engine's CPU-only defaults (SGLang
    # gets CUDA_VISIBLE_DEVICES=-1); --env KEY=VALUE here overrides them.
    for kv in env:
        cmd += ["--env", kv]
    cmd += ["--env", f"PYTHONPATH={overlay}"]  # after the core package path, ahead of the pinned engine
    for fam in families:
        cmd += ["--family", fam]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except OSError as e:
        raise RuntimeError(f"cannot start replay: {e}") from e
    try:
        return read_cases(out_dir, proc.returncode)
    except RuntimeError as e:
        raise RuntimeError(f"{e}\n{proc.stderr[-2000:] or proc.stdout[-2000:]}") from e


def _cancel(signum: int, _frame: object) -> None:
    raise Cancelled(signum)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=sorted(set(ENGINES) | COMPILED_ENGINES))
    ap.add_argument("--pr", required=True, type=int, help="upstream pull request number")
    ap.add_argument("--family", action="append", default=[], help="fixture family to replay (repeatable; default: all)")
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra worker environment, overrides defaults (repeatable)",
    )
    ap.add_argument("--json", type=Path, help="also write the report as JSON")
    ap.add_argument("--build-jobs", type=int, help="parallel compiled build jobs (default: 2)")
    ap.add_argument(
        "--build-timeout",
        type=int,
        metavar="SECONDS",
        help="timeout for each compiled build, including its smoke test (default: 3600)",
    )
    a = ap.parse_args()
    if (
        a.pr <= 0
        or (a.build_jobs is not None and a.build_jobs <= 0)
        or (a.build_timeout is not None and a.build_timeout <= 0)
    ):
        ap.error("--pr, --build-jobs and --build-timeout must be positive")
    if a.engine in COMPILED_ENGINES:
        if a.env:
            ap.error(
                "--env is only supported for Python engines; "
                "compiled verification uses allowlisted environment variables"
            )
        # Keep standalone Python-engine imports independent of compiled support.
        import verify_compiled_pr

        return verify_compiled_pr.verify(
            ROOT,
            a.engine,
            a.pr,
            a.family,
            a.json,
            a.build_jobs or 2,
            a.build_timeout if a.build_timeout is not None else verify_compiled_pr.DEFAULT_BUILD_TIMEOUT,
        )
    if a.build_jobs is not None or a.build_timeout is not None:
        ap.error("--build-jobs and --build-timeout are only supported for compiled engines")
    if any(kv.partition("=")[0] == "PYTHONPATH" for kv in a.env):
        ap.error("--env PYTHONPATH is reserved for the PR overlay")

    try:
        expected = expected_ids(ROOT, a.family)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"invalid fixture selection: {e}", file=sys.stderr)
        return 3
    repo, package, prefix = ENGINES[a.engine]
    pr = gh_json(f"repos/{repo}/pulls/{a.pr}")
    base, head = pr["base"]["sha"], pr["head"]["sha"]  # type: ignore[index]
    entries = gh_json(f"repos/{repo}/pulls/{a.pr}/files", "--paginate")
    plan = overlay_plan(entries, prefix)  # type: ignore[arg-type]
    if not plan:
        print(f"{repo}#{a.pr} changes no Python files under {prefix}; nothing to verify.", file=sys.stderr)
        return 2
    label = f"{repo}#{a.pr}  base {base[:9]} -> head {head[:9]}"

    root = package_root(a.engine, package)
    try:
        version, record = install_record(root, package)
    except (OSError, RuntimeError) as e:
        print(f"{label}: cannot verify the installed {a.engine}: {e}", file=sys.stderr)
        return 3
    if changed := changed_files(record):
        print(
            f"{label}: the installed {a.engine} differs from its install record in {len(changed)} file(s), "
            f"e.g. {changed[0]}. Reinstall it with scripts/engines/{a.engine}.sh (remove .venvs/{a.engine} and "
            f".engines/{a.engine} first) before verifying.",
            file=sys.stderr,
        )
        return 3
    if missing := missing_in_pinned(plan, root, prefix):
        reason = (
            f"cannot replay on the pinned {a.engine} {version}: {len(missing)} file(s) the PR changes "
            f"exist at the PR's base but not in the pinned package: {', '.join(missing)}"
        )
        print(f"{label}: {reason}", file=sys.stderr)
        print("The pinned engine has moved or deleted these files since the PR's base (the PR", file=sys.stderr)
        print("probably predates a refactor). Overlaying them would add files nothing imports, so", file=sys.stderr)
        print("base and head would replay the same pinned code. Nothing was replayed; this is", file=sys.stderr)
        print("not a result about the PR. Rebase the PR onto the pinned release, or verify it", file=sys.stderr)
        print("against an engine version that still has these files.", file=sys.stderr)
        if a.json:
            unreplayable = {
                "engine": a.engine,
                "repo": repo,
                "pr": a.pr,
                "base": base,
                "head": head,
                "files": list(plan),
                "status": "unreplayable",
                "error": reason,
                "missing_in_pinned": missing,
                "build": "hybrid",
                "pinned": {"package": package, "version": version, "files_verified": len(record), "unchanged": True},
            }
            a.json.write_text(json.dumps(unreplayable, indent=2))
        return 3

    work = Path(tempfile.mkdtemp(prefix=f"verify-{a.engine}-{a.pr}-"))
    previous = signal.signal(signal.SIGTERM, _cancel)
    code, stage = 3, "download"
    results: dict[str, dict[str, Case]] = {}
    contents: dict[str, dict[str, bytes | None]] = {}
    views: dict[str, list[list[object]]] = {}
    try:
        # Every file the PR has at a side is fetched at that exact SHA before any replay.
        for i, (side, sha) in enumerate((("base", base), ("head", head))):
            contents[side] = {f: gh_raw(repo, f, sha) if sides[i] else None for f, sides in plan.items()}
        for side in ("base", "head"):
            stage = side
            overlay = work / f"{side}-overlay"
            pkg = overlay / package
            shutil.copytree(root, pkg, ignore=shutil.ignore_patterns("__pycache__"))
            for f, data in contents[side].items():
                target = pkg / f[len(prefix) :]
                target.unlink(missing_ok=True)
                if data is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            if (found := package_root(a.engine, package, overlay)).resolve() != pkg.resolve():
                raise RuntimeError(f"the overlay is not imported first: {package} resolves to {found}")
            out = work / side
            out.mkdir()
            results[side] = replay(a.engine, a.family, out, a.env, overlay)
            views[side] = replay_view(out)
        code = 0
    except (KeyboardInterrupt, Cancelled) as e:
        signum = e.signum if isinstance(e, Cancelled) else int(signal.SIGINT)
        print(f"{label}: cancelled during {stage} (signal {signum})", file=sys.stderr)
        code = 128 + signum
    except DownloadError as e:
        print(f"{label}: {e}", file=sys.stderr)
        print("Nothing was replayed. Files the PR adds or deletes are not downloaded at the side", file=sys.stderr)
        print("where they do not exist, so this is a download failure, not a deletion.", file=sys.stderr)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        print(f"{label}: replay at {stage} failed: {e}", file=sys.stderr)
        print("If the engine failed to import, the PR may depend on changes that are", file=sys.stderr)
        print("not in the pinned engine.", file=sys.stderr)
    finally:
        signal.signal(signal.SIGTERM, previous)
        shutil.rmtree(work, ignore_errors=True)
        if changed := changed_files(record):
            print(f"the installed {a.engine} CHANGED during verification: {', '.join(changed)}", file=sys.stderr)
            code = 3
        elif code not in (0, 3):
            print(f"installed {a.engine} unchanged ({len(record)} recorded files verified)", file=sys.stderr)
    if code:
        return code

    try:
        comparison = compare(results["base"], results["head"], expected)
    except RuntimeError as e:
        print(f"{label}: {e}", file=sys.stderr)
        return 3
    digest = {
        side: {f: None if data is None else hashlib.sha256(data).hexdigest() for f, data in files.items()}
        for side, files in contents.items()
    }
    # Possible when the fixtures never reach the changed code, so a note, not an error.
    identical = views["base"] == views["head"] and any(digest["base"][f] != digest["head"][f] for f in plan)
    report: dict[str, object] = {
        "engine": a.engine,
        "repo": repo,
        "pr": a.pr,
        "base": base,
        "head": head,
        "files": list(plan),
        "status": "compared",
        "missing_in_pinned": [],
        **comparison,
        "identical_replays": identical,
        "build": "hybrid",
        "pinned": {"package": package, "version": version, "files_verified": len(record), "unchanged": True},
        # sha256 of each overlaid file at each side; null where the PR's file does not exist at that side
        "overlay": [{"file": f, "base": digest["base"][f], "head": digest["head"][f]} for f in plan],
    }
    print(label)
    print(
        f"(hybrid build: {len(plan)} PR file(s) overlaid on a copy of the pinned {a.engine} {version}; "
        f"installed {a.engine} unchanged)"
    )
    print_comparison(comparison)
    if identical:
        print(
            "note: base and head replays are identical in every case, check and observed output, although the "
            "overlaid files differ. The selected fixtures may not reach the changed code."
        )
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
    return 1 if comparison["regressed"] else 0


if __name__ == "__main__":
    sys.exit(main())
