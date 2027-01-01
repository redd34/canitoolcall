"""Verifier contracts with synthetic process output, never a real engine or API."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol

import pytest

BASE = "a" * 40
HEAD = "b" * 40
PREFIX = "python/sglang/"
# A synthetic PR touching every overlay case: modified, added, removed and renamed.
ENTRIES = [
    {"filename": "python/sglang/detector.py", "status": "modified"},
    {"filename": "python/sglang/added.py", "status": "added"},
    {"filename": "python/sglang/removed.py", "status": "removed"},
    {"filename": "python/sglang/new_name.py", "status": "renamed", "previous_filename": "python/sglang/old_name.py"},
    {"filename": "README.md", "status": "modified"},  # outside the package: ignored
]
# path -> (exists at base, exists at head), in report order
PLAN = {
    "python/sglang/detector.py": (True, True),
    "python/sglang/added.py": (False, True),
    "python/sglang/removed.py": (True, False),
    "python/sglang/old_name.py": (True, False),
    "python/sglang/new_name.py": (False, True),
}
FILES = list(PLAN)


def pr_file(path: str, ref: str) -> bytes:
    return f"# {ref}: {path}\n".encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_line(site: Path, path: Path) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
    return f"{path.relative_to(site).as_posix()},sha256={digest},{path.stat().st_size}\n"


@dataclass(frozen=True)
class ReplayOutput:
    reports: tuple[bytes, ...]
    returncode: int = 0


def document(value: object, returncode: int = 0) -> ReplayOutput:
    return ReplayOutput((json.dumps(value).encode("utf-8"),), returncode)


def cases(*entries: tuple[str, str], returncode: int = 0) -> ReplayOutput:
    # Only the report fields consumed by the verifier; these are not engine fixtures.
    return document({"cases": [{"fixture_id": key, "status": status} for key, status in entries]}, returncode)


@dataclass(frozen=True)
class Invocation:
    code: int
    stdout: str
    stderr: str
    report: Path
    replayed: tuple[str, ...]


GOOD = cases(("fam/a", "pass"), ("fam/b", "pass"))


class RunVerifier(Protocol):
    def __call__(
        self,
        before: ReplayOutput = GOOD,
        after: ReplayOutput = GOOD,
        *,
        during: Callable[[str], None] | None = None,
        installed_unchanged: bool = True,
    ) -> Invocation: ...


@pytest.fixture
def verifier() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "verify_upstream_pr.py"
    spec = importlib.util.spec_from_file_location("verify_upstream_pr", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def installed(tmp_path: Path) -> Path:
    """An unpacked-wheel layout like scripts/engines/sglang.sh makes: package plus dist-info with RECORD hashes."""
    site = tmp_path / "site"
    root = site / "sglang"
    root.mkdir(parents=True)
    (root / "__init__.py").write_bytes(b"")
    (root / "detector.py").write_bytes(b"# pinned parser\n\xff")
    (root / "removed.py").write_bytes(b"# pinned, deleted by the PR\n")
    (root / "old_name.py").write_bytes(b"# pinned, renamed by the PR\n")
    (root / "unrelated.py").write_bytes(b"# do not touch\n")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "detector.cpython-312.pyc").write_bytes(b"stale bytecode")
    info = site / "sglang-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: sglang\nVersion: 1.0.0\n")
    lines = [record_line(site, p) for p in sorted(root.glob("*.py"))]
    (info / "RECORD").write_text("".join(lines) + "sglang-1.0.0.dist-info/RECORD,,\n")
    return root


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def run_verifier(
    verifier: ModuleType,
    installed: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> RunVerifier:
    root = installed
    report = tmp_path / "comparison.json"
    temp = tmp_path / "temp"
    temp.mkdir()

    def gh_json(*args: str) -> object:
        if args == ("repos/sgl-project/sglang/pulls/1",):
            return {"base": {"sha": BASE}, "head": {"sha": HEAD}}
        assert args == ("repos/sgl-project/sglang/pulls/1/files", "--paginate")
        return ENTRIES

    def gh_raw(repo: str, path: str, ref: str) -> bytes:
        assert repo == "sgl-project/sglang" and ref in (BASE, HEAD)
        # Never asked for a file at a side where the PR says it does not exist.
        assert PLAN[path][ref == HEAD], (path, ref)
        return pr_file(path, ref)

    def package_root(engine: str, package: str, overlay: Path | None = None) -> Path:
        assert (engine, package) == ("sglang", "sglang")
        return root if overlay is None else overlay / "sglang"

    monkeypatch.setattr(verifier, "expected_ids", lambda *_: {"fam/a", "fam/b"})
    monkeypatch.setattr(verifier, "gh_json", gh_json)
    monkeypatch.setattr(verifier, "gh_raw", gh_raw)
    monkeypatch.setattr(verifier, "package_root", package_root)
    # Keep real tempfile allocation and real overlay I/O inside pytest's sandbox.
    monkeypatch.setattr(verifier.tempfile, "tempdir", str(temp))
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify", "--engine", "sglang", "--pr", "1", "--family", "fam", "--json", str(report)],
    )

    def invoke(
        before: ReplayOutput = GOOD,
        after: ReplayOutput = GOOD,
        *,
        during: Callable[[str], None] | None = None,
        installed_unchanged: bool = True,
    ) -> Invocation:
        replayed: list[str] = []
        pinned = tree(root)

        def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            assert cmd[:5] == ["uv", "run", "-q", "canitoolcall", "run"]
            assert cmd[cmd.index("--engine") + 1] == "sglang"
            assert cmd[cmd.index("--family") + 1] == "fam"
            assert cmd[cmd.index("--env") + 1] == "HF_HUB_OFFLINE=1"
            assert cmd[cmd.index("--track") + 1] == "development"  # an overlay is not the release
            assert kwargs["cwd"] == verifier.ROOT
            out = Path(cmd[cmd.index("--out") + 1])
            side = ("base", "head")[len(replayed)]
            assert out.name == side
            envs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--env"]
            assert envs[-1].startswith("PYTHONPATH=")
            overlay = Path(envs[-1].partition("=")[2]) / "sglang"
            ref = BASE if side == "base" else HEAD
            # The overlay is a full copy of the pinned package with the PR's side applied...
            expected = {k: v for k, v in pinned.items() if not k.startswith("__pycache__/")}
            for path, sides in PLAN.items():
                name = path[len(PREFIX) :]
                if sides[side == "head"]:
                    expected[name] = pr_file(path, ref)
                else:
                    expected.pop(name, None)
            assert tree(overlay) == expected
            # ...and the installed engine is untouched while the replay runs.
            assert tree(root) == pinned
            replayed.append(side)
            if during is not None:
                during(side)
            output = before if side == "base" else after
            for i, payload in enumerate(output.reports):
                (out / f"report-{i}.json").write_bytes(payload)
            return subprocess.CompletedProcess(cmd, output.returncode, "synthetic replay\n", "synthetic diagnostic\n")

        monkeypatch.setattr(verifier.subprocess, "run", run)
        try:
            code = verifier.main()
        finally:
            if installed_unchanged:
                assert tree(root) == pinned
            # The disposable workspaces are gone, whatever happened.
            assert list(temp.iterdir()) == []
        captured = capsys.readouterr()
        return Invocation(code, captured.out, captured.err, report, tuple(replayed))

    return invoke


@pytest.mark.parametrize(
    ("before", "after", "code", "changed", "fixed", "regressed"),
    [
        pytest.param(
            cases(("fam/a", "pass"), ("fam/b", "pass")),
            cases(("fam/a", "pass"), ("fam/b", "pass")),
            0,
            [],
            0,
            0,
            id="unchanged",
        ),
        pytest.param(
            cases(("fam/a", "pass"), ("fam/b", "soft_pass")),
            cases(("fam/b", "fail"), ("fam/a", "fail"), returncode=1),
            1,
            [["fam/a", "pass", "fail"], ["fam/b", "soft_pass", "fail"]],
            0,
            2,
            id="regressions-and-reordered-inventory",
        ),
        pytest.param(
            cases(("fam/a", "fail"), ("fam/b", "fail"), returncode=1),
            cases(("fam/a", "pass"), ("fam/b", "soft_pass")),
            0,
            [["fam/a", "fail", "pass"], ["fam/b", "fail", "soft_pass"]],
            2,
            0,
            id="improvements",
        ),
        pytest.param(
            cases(("fam/a", "fail"), ("fam/b", "unsupported"), returncode=1),
            cases(("fam/a", "fail"), ("fam/b", "unsupported"), returncode=1),
            0,
            [],
            0,
            0,
            id="existing-failures-and-unsupported",
        ),
        pytest.param(
            cases(("fam/a", "pass"), ("fam/b", "pass")),
            cases(("fam/a", "soft_pass"), ("fam/b", "pass")),
            0,
            [["fam/a", "pass", "soft_pass"]],
            0,
            0,
            id="other-changes",
        ),
    ],
)
def test_valid_comparison_preserves_cli_contract(
    run_verifier: RunVerifier,
    before: ReplayOutput,
    after: ReplayOutput,
    code: int,
    changed: list[list[str]],
    fixed: int,
    regressed: int,
) -> None:
    result = run_verifier(before, after)
    count = len(json.loads(before.reports[0])["cases"])
    unsupported = sum(c["status"] == "unsupported" for c in json.loads(after.reports[0])["cases"])
    # The overlaid files differ at base and head, so identical replays get a note (and keep their exit code).
    identical = before.reports == after.reports
    note = (
        "note: base and head replays are identical in every case, check and observed output, although the "
        "overlaid files differ. The selected fixtures may not reach the changed code.\n"
    )
    assert result.code == code
    assert result.replayed == ("base", "head")
    assert result.stderr == ""
    assert result.stdout == (
        f"sgl-project/sglang#1  base {BASE[:9]} -> head {HEAD[:9]}\n"
        "(hybrid build: 5 PR file(s) overlaid on a copy of the pinned sglang 1.0.0; installed sglang unchanged)\n"
        f"fixtures replayed: {count} ({unsupported} unsupported)   fixed: {fixed}   regressed: {regressed}   "
        f"other changes: {len(changed) - fixed - regressed}\n"
        + "".join(f"  {key}: {old} -> {new}\n" for key, old, new in changed)
        + (note if identical else "")
    )
    assert json.loads(result.report.read_text()) == {
        "engine": "sglang",
        "repo": "sgl-project/sglang",
        "pr": 1,
        "base": BASE,
        "head": HEAD,
        "files": FILES,
        "status": "compared",
        "missing_in_pinned": [],
        "fixtures": count,
        "unsupported": unsupported,
        "changed": changed,
        "changed_modes": {},
        "fixed": fixed,
        "regressed": regressed,
        "identical_replays": identical,
        "build": "hybrid",
        "pinned": {"package": "sglang", "version": "1.0.0", "files_verified": 5, "unchanged": True},
        "overlay": [
            {
                "file": path,
                "base": sha256(pr_file(path, BASE)) if sides[0] else None,
                "head": sha256(pr_file(path, HEAD)) if sides[1] else None,
            }
            for path, sides in PLAN.items()
        ],
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(cases(("fam/a", "pass"), ("fam/b", "pass")), cases(("fam/a", "pass")), id="missing"),
        pytest.param(cases(("fam/a", "pass")), cases(("fam/a", "pass"), ("fam/b", "fail")), id="added"),
        pytest.param(cases(("fam/a", "pass")), cases(("fam/b", "pass")), id="same-size-different-ids"),
    ],
)
def test_incomparable_inventories_are_not_reported_as_success(
    run_verifier: RunVerifier, before: ReplayOutput, after: ReplayOutput
) -> None:
    result = run_verifier(before, after)
    assert result.code == 3
    assert result.replayed == ("base", "head")
    assert result.stderr and "Traceback" not in result.stderr
    assert result.stdout == ""
    assert not result.report.exists()


@pytest.mark.parametrize(
    ("before", "after", "diagnostic"),
    [
        (cases(("fam/a", "fail")), cases(("fam/a", "pass")), "missing at both revisions: fam/b"),
        (
            cases(("fam/a", "error"), ("fam/b", "pass")),
            cases(("fam/a", "pass"), ("fam/b", "pass")),
            "harness error at base: fam/a",
        ),
        (
            cases(("fam/a", "unsupported"), ("fam/b", "pass")),
            cases(("fam/a", "pass"), ("fam/b", "pass")),
            "fam/a: unsupported -> pass",
        ),
        (
            cases(("fam/a", "unsupported"), ("fam/b", "unsupported")),
            cases(("fam/a", "unsupported"), ("fam/b", "unsupported")),
            "no supported fixtures",
        ),
    ],
)
def test_unreliable_comparison_has_no_fix_claim(run_verifier, before, after, diagnostic):
    result = run_verifier(before, after)
    assert result.code == 3 and diagnostic in result.stderr
    assert result.stdout == "" and not result.report.exists()


@pytest.mark.parametrize("side", ["base", "head"])
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(ReplayOutput(()), id="missing-report"),
        pytest.param(ReplayOutput(cases(("fam/a", "pass")).reports * 2), id="multiple-reports"),
        pytest.param(cases(("fam/a", "pass"), returncode=2), id="process-error-with-json"),
        pytest.param(cases(("fam/a", "pass"), returncode=-9), id="terminated-with-json"),
        pytest.param(ReplayOutput((b"{",)), id="malformed-json"),
        pytest.param(ReplayOutput((b"\xff",)), id="non-utf8"),
        pytest.param(document([]), id="report-not-object"),
        pytest.param(document({}), id="missing-cases"),
        pytest.param(document({"cases": {}}), id="cases-not-list"),
        pytest.param(document({"cases": None}), id="null-cases"),
        pytest.param(cases(), id="empty-cases"),
        pytest.param(document({"cases": ["fam/a"]}), id="case-not-object"),
        pytest.param(document({"cases": [{"status": "pass"}]}), id="missing-id"),
        pytest.param(cases(("", "pass")), id="empty-id"),
        pytest.param(cases((" \t", "pass")), id="blank-id"),
        pytest.param(document({"cases": [{"fixture_id": 1, "status": "pass"}]}), id="numeric-id"),
        pytest.param(document({"cases": [{"fixture_id": None, "status": "pass"}]}), id="null-id"),
        pytest.param(document({"cases": [{"fixture_id": [], "status": "pass"}]}), id="unhashable-id"),
        pytest.param(cases(("fam/a", "pass"), ("fam/a", "pass")), id="duplicate-id-same-status"),
        pytest.param(cases(("fam/a", "fail"), ("fam/a", "pass")), id="duplicate-id-different-status"),
        pytest.param(document({"cases": [{"fixture_id": "fam/a"}]}), id="missing-status"),
        pytest.param(cases(("fam/a", "unknown")), id="unknown-status"),
        pytest.param(document({"cases": [{"fixture_id": "fam/a", "status": []}]}), id="non-string-status"),
    ],
)
def test_invalid_replay_returns_3_and_restores_files(run_verifier: RunVerifier, bad: ReplayOutput, side: str) -> None:
    good = cases(("fam/a", "pass"))
    result = run_verifier(bad, good) if side == "base" else run_verifier(good, bad)
    assert result.code == 3
    assert result.replayed == (("base",) if side == "base" else ("base", "head"))
    assert result.stderr and side in result.stderr and "Traceback" not in result.stderr
    assert result.stdout == ""
    assert not result.report.exists()


@pytest.mark.parametrize(
    ("os_name", "files", "expected"),
    [
        ("posix", ["bin/python", "bin/python3.12"], "bin/python3.12"),
        ("posix", ["bin/python"], "bin/python"),
        ("nt", ["Scripts/python.exe", "Scripts/pythonw.exe", "bin/python3.12"], "Scripts/python.exe"),
    ],
)
def test_package_root_uses_the_platform_venv_interpreter(
    verifier: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, os_name: str, files: list[str], expected: str
) -> None:
    """No Windows machine here: the platform check is faked. The interpreter is never started."""
    venv = tmp_path / ".venvs" / "sglang"
    for name in files:
        (venv / name).parent.mkdir(parents=True, exist_ok=True)
        (venv / name).touch()

    class Started(Exception):
        pass

    def run(cmd: list[str], **kwargs: object) -> None:
        raise Started(cmd[0])

    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    with monkeypatch.context() as m:
        m.setattr(verifier.subprocess, "run", run)
        m.setattr("canitoolcall.adapters.os.name", os_name)
        with pytest.raises(Started) as started:
            verifier.package_root("sglang", "sglang")
    assert started.value.args == (str(venv / expected),)


def test_download_failure_is_not_a_deletion(
    verifier: ModuleType, run_verifier: RunVerifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gh_raw(repo: str, path: str, ref: str) -> bytes:
        assert PLAN[path][ref == HEAD], (path, ref)
        if (path, ref) == ("python/sglang/detector.py", HEAD):
            raise verifier.DownloadError(f"cannot download {path} at {ref}: HTTP 502")
        return pr_file(path, ref)

    monkeypatch.setattr(verifier, "gh_raw", gh_raw)
    result = run_verifier()
    assert result.code == 3
    assert result.replayed == ()  # every download happens before either replay
    assert f"cannot download python/sglang/detector.py at {HEAD}: HTTP 502" in result.stderr
    assert "download failure, not a deletion" in result.stderr
    assert BASE[:9] in result.stderr and HEAD[:9] in result.stderr
    assert result.stdout == "" and not result.report.exists()


def test_gh_raw_reports_failures_instead_of_returning_nothing(
    verifier: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 1, b"", b"gh: Not Found (HTTP 404)\n")

    monkeypatch.setattr(verifier.subprocess, "run", run)
    with pytest.raises(
        verifier.DownloadError, match=r"python/sglang/x.py at " + BASE + r": gh: Not Found \(HTTP 404\)"
    ):
        verifier.gh_raw("sgl-project/sglang", "python/sglang/x.py", BASE)


@pytest.mark.parametrize(
    ("entry", "plan"),
    [
        ({"filename": "p/a.py", "status": "modified"}, {"p/a.py": (True, True)}),
        ({"filename": "p/a.py", "status": "changed"}, {"p/a.py": (True, True)}),
        ({"filename": "p/a.py", "status": "added"}, {"p/a.py": (False, True)}),
        ({"filename": "p/a.py", "status": "copied"}, {"p/a.py": (False, True)}),
        ({"filename": "p/a.py", "status": "removed"}, {"p/a.py": (True, False)}),
        (
            {"filename": "p/b.py", "status": "renamed", "previous_filename": "p/a.py"},
            {"p/a.py": (True, False), "p/b.py": (False, True)},
        ),
        ({"filename": "p/b.py", "status": "renamed", "previous_filename": "q/a.py"}, {"p/b.py": (False, True)}),
        ({"filename": "p/a.json", "status": "modified"}, {}),
        ({"filename": "q/a.py", "status": "removed"}, {}),
    ],
)
def test_overlay_plan_follows_github_file_status(
    verifier: ModuleType, entry: dict[str, str], plan: dict[str, tuple[bool, bool]]
) -> None:
    assert verifier.overlay_plan([entry], "p/") == plan


@pytest.mark.parametrize("side", ["base", "head"])
def test_ctrl_c_mid_replay_leaves_installed_engine_unchanged(run_verifier: RunVerifier, side: str) -> None:
    def interrupt(current: str) -> None:
        if current == side:
            raise KeyboardInterrupt

    result = run_verifier(during=interrupt)
    assert result.code == 130
    assert result.replayed == (("base",) if side == "base" else ("base", "head"))
    assert f"cancelled during {side} (signal 2)" in result.stderr
    assert "installed sglang unchanged (5 recorded files verified)" in result.stderr
    assert result.stdout == "" and not result.report.exists()


def test_sigterm_mid_replay_cleans_up_and_restores_the_handler(run_verifier: RunVerifier) -> None:
    before = signal.getsignal(signal.SIGTERM)
    result = run_verifier(during=lambda side: signal.raise_signal(signal.SIGTERM))
    assert result.code == 143
    assert result.replayed == ("base",)
    assert "cancelled during base (signal 15)" in result.stderr
    assert "installed sglang unchanged" in result.stderr
    assert signal.getsignal(signal.SIGTERM) == before


def test_installed_engine_changed_during_run_is_reported(run_verifier: RunVerifier, installed: Path) -> None:
    def tamper(side: str) -> None:
        if side == "head":
            (installed / "unrelated.py").write_bytes(b"# written through by something else\n")

    result = run_verifier(during=tamper, installed_unchanged=False)
    assert result.code == 3
    assert f"the installed sglang CHANGED during verification: {installed / 'unrelated.py'}" in result.stderr
    assert result.stdout == "" and not result.report.exists()


@pytest.mark.parametrize("damage", ["modified", "missing"])
def test_refuses_an_installed_engine_that_differs_from_its_record(
    run_verifier: RunVerifier, installed: Path, damage: str
) -> None:
    # e.g. left behind by an interrupted run of the earlier swap-in-place verifier
    if damage == "modified":
        (installed / "detector.py").write_bytes(b"# swapped in by an earlier run\n")
    else:
        (installed / "removed.py").unlink()
    result = run_verifier()
    assert result.code == 3
    assert result.replayed == ()
    assert "differs from its install record in 1 file(s)" in result.stderr
    assert "scripts/engines/sglang.sh" in result.stderr


def test_refuses_without_an_install_record(run_verifier: RunVerifier, installed: Path) -> None:
    (installed.parent / "sglang-1.0.0.dist-info" / "RECORD").write_text("")
    result = run_verifier()
    assert result.code == 3 and result.replayed == ()
    assert "cannot verify the installed sglang: no install record with file hashes" in result.stderr


def test_refuses_an_overlay_that_is_not_imported_first(
    verifier: ModuleType, run_verifier: RunVerifier, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verifier, "package_root", lambda engine, package, overlay=None: installed)
    result = run_verifier()
    assert result.code == 3 and result.replayed == ()
    assert f"the overlay is not imported first: sglang resolves to {installed}" in result.stderr


def test_pythonpath_is_reserved_for_the_overlay(
    verifier: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verifier, "gh_json", lambda *a: pytest.fail("must not request metadata"))
    monkeypatch.setattr(sys, "argv", ["verify", "--engine", "sglang", "--pr", "1", "--env", "PYTHONPATH=/elsewhere"])
    with pytest.raises(SystemExit) as exc:
        verifier.main()
    assert exc.value.code == 2
    assert "--env PYTHONPATH is reserved for the PR overlay" in capsys.readouterr().err


def test_package_root_with_overlay_uses_the_worker_path(
    verifier: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interpreter is never started: the fake records the environment it would get."""
    seen: list[dict[str, str] | None] = []

    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(kwargs["env"])  # type: ignore[arg-type]
        return subprocess.CompletedProcess(cmd, 0, f"{tmp_path / 'overlay' / 'sglang'}\n", "")

    monkeypatch.setattr(verifier.subprocess, "run", run)
    monkeypatch.setenv("PYTHONPATH", "/from/the/shell")
    monkeypatch.setenv("VIRTUAL_ENV", "/main/env")
    assert verifier.package_root("sglang", "sglang", tmp_path / "overlay") == tmp_path / "overlay" / "sglang"
    assert verifier.package_root("sglang", "sglang") == tmp_path / "overlay" / "sglang"
    env = seen[0]
    assert env is not None and env["PYTHONPATH"] == str(tmp_path / "overlay") and "VIRTUAL_ENV" not in env
    assert seen[1] is None


def checked(status: str, detail: str | None) -> dict[str, object]:
    return {
        "fixture_id": "fam/a",
        "status": status,
        "checks": [{"check": "expected_match", "strategy": "token", "status": status, "detail": detail}],
    }


def test_same_statuses_with_different_checks_get_no_note(run_verifier: RunVerifier) -> None:
    before = document(
        {"cases": [checked("fail", "tool_calls: expected ['f'], got []"), {"fixture_id": "fam/b", "status": "pass"}]}, 1
    )
    after = document(
        {
            "cases": [
                checked("fail", "tool_calls[0].arguments: expected '{}', got '{'"),
                {"fixture_id": "fam/b", "status": "pass"},
            ]
        },
        1,
    )
    result = run_verifier(before, after)
    assert result.code == 0 and "fixed: 0   regressed: 0   other changes: 0" in result.stdout
    assert "note:" not in result.stdout
    assert json.loads(result.report.read_text())["identical_replays"] is False


# The vllm#58829 shape: the PR modifies a file the pinned engine no longer has
# (vllm#63569 deleted it), so overlaying it would change nothing that is imported.
MOVED = "python/sglang/llama_tool_parser.py"


@pytest.mark.parametrize(
    ("entries", "missing"),
    [
        pytest.param([{"filename": MOVED, "status": "modified"}], [MOVED], id="modified"),
        pytest.param([{"filename": MOVED, "status": "removed"}], [MOVED], id="removed"),
        pytest.param(
            [{"filename": "python/sglang/new_parser.py", "status": "renamed", "previous_filename": MOVED}],
            [MOVED],
            id="renamed-away",
        ),
        # Partial comparisons are refused too: the replay would drop part of the PR without saying so.
        pytest.param([*ENTRIES, {"filename": MOVED, "status": "modified"}], [MOVED], id="mixed"),
        pytest.param(
            [{"filename": MOVED, "status": "modified"}, {"filename": "python/sglang/gone.py", "status": "modified"}],
            [MOVED, "python/sglang/gone.py"],
            id="every-file-named",
        ),
    ],
)
def test_pr_file_missing_from_the_pinned_engine_is_unreplayable(
    verifier: ModuleType,
    run_verifier: RunVerifier,
    monkeypatch: pytest.MonkeyPatch,
    entries: list[dict[str, str]],
    missing: list[str],
) -> None:
    monkeypatch.setattr(
        verifier, "gh_json", lambda *a: {"base": {"sha": BASE}, "head": {"sha": HEAD}} if len(a) == 1 else entries
    )
    monkeypatch.setattr(verifier, "gh_raw", lambda *a: pytest.fail("must not download"))
    result = run_verifier()
    assert result.code == 3
    assert result.replayed == ()
    assert result.stdout == ""
    assert result.stderr.startswith(
        f"sgl-project/sglang#1  base {BASE[:9]} -> head {HEAD[:9]}: cannot replay on the pinned sglang 1.0.0: "
        f"{len(missing)} file(s) the PR changes exist at the PR's base but not in the pinned package: "
        f"{', '.join(missing)}\n"
    )
    assert "predates a refactor" in result.stderr and "not a result about the PR" in result.stderr
    report = json.loads(result.report.read_text())
    assert report["status"] == "unreplayable" and report["missing_in_pinned"] == missing
    assert not {"fixtures", "fixed", "regressed", "changed"} & report.keys()


@pytest.mark.parametrize(
    ("entry", "missing"),
    [
        ({"filename": "p/detector.py", "status": "modified"}, []),
        ({"filename": "p/absent.py", "status": "modified"}, ["p/absent.py"]),
        ({"filename": "p/absent.py", "status": "added"}, []),  # new in the PR: nothing to diverge from
        ({"filename": "p/absent.py", "status": "copied"}, []),
        ({"filename": "p/absent.py", "status": "removed"}, ["p/absent.py"]),
        ({"filename": "p/new.py", "status": "renamed", "previous_filename": "p/detector.py"}, []),
        ({"filename": "p/new.py", "status": "renamed", "previous_filename": "p/absent.py"}, ["p/absent.py"]),
        ({"filename": "p/sub/absent.py", "status": "added"}, []),
    ],
)
def test_missing_in_pinned_exempts_only_files_the_pr_adds(
    verifier: ModuleType, installed: Path, entry: dict[str, str], missing: list[str]
) -> None:
    plan = verifier.overlay_plan([entry], "p/")
    assert verifier.missing_in_pinned(plan, installed, "p/") == missing
