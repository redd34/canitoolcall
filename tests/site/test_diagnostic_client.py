"""Exercise the example with synthetic, local inputs. No probe or network needed."""

from __future__ import annotations

import io
import json
import runpy
import urllib.request
from pathlib import Path

import pytest

from canitoolcall.lookup import DEFAULT_MATRIX

diagnose = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples" / "diagnose.py"))["main"]
MODEL = "org/Alpha-7B"


def matrix(path: Path, *, status: str = "pass", shared: bool = False, verified: bool = True) -> Path:
    empty = dict.fromkeys(("pass", "soft_pass", "fail", "error", "unsupported"), 0)
    counts = {**empty, status: 1}
    evidence = {
        "basis": "unscored" if status == "unsupported" else "shared" if shared else "direct",
        "reference_models": ["org/Alpha-3B" if shared else MODEL],
        "direct": empty if shared else counts,
        "shared": counts if shared else empty,
    }
    result = {"status": status, "counts": counts}
    cell = {
        **result,
        "family": "alpha",
        "engine": "engine",
        "engine_version": "1.0",
        "run_at": "2026-01-01T00:00:00Z",
        "page": "family.html",
        "fixtures_digest_matches": verified,
        "models": {MODEL: {**result, "page": "model.html", "evidence": evidence}},
    }
    data = {
        "schema_version": "1.3",
        "families": ["alpha"],
        "family_info": {"alpha": {"models": [MODEL]}},
        "engines": [{"name": "engine"}],
        "cells": [cell],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("status", "shared", "hint"),
    [
        ("fail", False, "Follow the fixture links"),
        ("pass", True, "only from other reference models"),
        ("unsupported", False, "No scored replay"),
    ],
)
def test_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str, shared: bool, hint: str) -> None:
    path = matrix(tmp_path / "matrix.json", status=status, shared=shared)
    assert diagnose([MODEL, "--engine", "engine", "--matrix", str(path)]) == 0
    text = capsys.readouterr().out
    assert "engine 1.0" in text and "2026-01-01" in text and f"{status}=1" in text
    if status == "fail":
        assert "direct" in text
    assert (path.resolve().parent / "model.html").as_uri() in text and hint in text


def test_scope_and_unknown_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = matrix(tmp_path / "matrix.json", verified=False)
    args = ["--engine", "engine", "--matrix", str(path)]
    assert diagnose([MODEL, *args]) == 0
    text = capsys.readouterr().out
    assert "family.html" in text and "model.html" not in text and "no verdict" in text
    for model in ("org/Unknown", "alpha"):
        assert diagnose([model, *args]) == 2
        output = capsys.readouterr()
        assert output.err and not output.out


def test_published_opt_in_and_minimal_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[str] = []

    def fetch(req: urllib.request.Request, **kwargs: object) -> io.BytesIO:
        requests.append(req.full_url)
        return io.BytesIO(matrix(tmp_path / "matrix.json").read_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    args = [MODEL, "--engine", "engine"]
    assert diagnose([*args, "--matrix", "https://example.invalid/matrix.json"]) == 2
    capsys.readouterr()
    path = tmp_path / "summary.json"
    row = {"scenario_id": "single-call", "api": "chat", "stream": True, "status": "fail", "check": "scenario"}
    counts = {"pass": 0, "fail": 1, "skip": 0, "error": 0}
    data = {"schema_version": "1.0", "summary": counts, "outcomes": [row]}
    args.extend(["--published", "--summary", str(path)])
    path.write_text(json.dumps({**data, "raw": "PRIVATE"}), encoding="utf-8")
    assert diagnose(args) == 2
    output = capsys.readouterr()
    assert not output.out and "PRIVATE" not in output.err and not requests
    path.write_text(json.dumps(data), encoding="utf-8")
    assert diagnose(args) == 0
    text = capsys.readouterr().out
    assert "chat / single-call / stream" in text and "Verify the model and engine pin separately" in text
    assert requests == [DEFAULT_MATRIX]
