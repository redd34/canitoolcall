"""The family generators' ``--check`` / write path must only touch files they own."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SHARED = Path(__file__).resolve().parents[2] / "scripts" / "fixtures" / "_shared" / "core.py"


@pytest.fixture(scope="module")
def shared_core():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("fixtures_shared_core", SHARED)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_check_and_write_ignore_derived_truncated(shared_core, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(shared_core, "REPO_ROOT", tmp_path)
    out = tmp_path / "fixtures" / "fam"
    out.mkdir(parents=True)
    derived = out / shared_core.DERIVED_OUT_NAME
    derived.write_text("derived\n")
    outputs = {"basic.jsonl": "a\n", "family.json": "{}\n"}

    assert shared_core.emit_family(out, outputs, check=True) == 1  # nothing written yet
    assert shared_core.emit_family(out, outputs, check=False) == 0
    assert derived.read_text() == "derived\n"  # not deleted
    assert shared_core.emit_family(out, outputs, check=True) == 0  # derived file is not "out of date"

    (out / "leftover.jsonl").write_text("x\n")  # an owned file the generator no longer emits
    assert shared_core.emit_family(out, outputs, check=True) == 1
    assert shared_core.emit_family(out, outputs, check=False) == 0
    assert not (out / "leftover.jsonl").exists() and derived.exists()
