"""Unsupported reason codes on real examples: adapters, worker, runner, reports, matrix.json and lookup.

Each example is a fixture that the 2027-01-01 snapshot recorded as ``unsupported``.
The adapters run here without their engines: ``supports`` never imports one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from canitoolcall.adapters import load_adapter
from canitoolcall.adapters.base import Adapter, ReplayInput
from canitoolcall.adapters.llamacpp import LlamaCppAdapter, gguf_stem
from canitoolcall.adapters.worker import replay
from canitoolcall.chunking import ChunkStrategy
from canitoolcall.fixtures import Family, Fixture, default_fixtures_dir, load_families, load_fixtures
from canitoolcall.lookup import LookupFailure, check_version, format_table, lookup
from canitoolcall.matrix import build_matrix, load_results, matrix_json
from canitoolcall.results import REASON_CODES, CaseResult, RunResults, Status, legacy_reason_code
from canitoolcall.runner import evaluate

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT = REPO / "results" / "2027-01-01"
LEGACY = REPO / "results" / "2026-12-17"  # the last snapshot written before reports had codes
CORPUS = default_fixtures_dir()

EXAMPLES: dict[str, tuple[str, str]] = {
    # code: (engine, fixture id). The reasons are the ones recorded in the snapshot.
    "missing_parser": ("mlx_lm", "deepseek/vllm-v3-single-call-cut-before-call-end"),
    "unmapped_route": ("sglang", "seed-oss/truncated-second-parallel-call"),
    "unavailable_assets": ("llamacpp", "llama/l4-vllm-pythonic-no-call"),  # no authoritative Llama 4 template
    "unsupported_assumption": ("vllm", "gpt-oss/vllm-sequential-calls"),  # stop_token_ignored
}

pytestmark = pytest.mark.skipif(
    not SNAPSHOT.is_dir() or not LEGACY.is_dir() or not CORPUS.is_dir(),
    reason="needs the committed snapshots and fixture corpus",
)


@pytest.fixture(scope="module")
def runs() -> dict[str, RunResults]:
    return {r.engine.name: r for r in load_results(SNAPSHOT)}


@pytest.fixture(scope="module")
def legacy_runs() -> dict[str, RunResults]:
    return {r.engine.name: r for r in load_results(LEGACY)}


@pytest.fixture(scope="module")
def corpus() -> tuple[dict[str, Fixture], dict[str, Family]]:
    return {f.id: f for f in load_fixtures([CORPUS])}, load_families(CORPUS)


def _adapter(engine: str, gguf_dir: Path) -> Adapter:
    # llama.cpp's support depends on vocab GGUFs on disk; use an empty directory unless a test adds one.
    return LlamaCppAdapter(gguf_dir=gguf_dir) if engine == "llamacpp" else load_adapter(engine)


def _recorded(runs: dict[str, RunResults], engine: str, fixture_id: str) -> CaseResult:
    case = next(c for c in runs[engine].cases if c.fixture_id == fixture_id)
    assert case.status is Status.UNSUPPORTED
    return case


def _case_schema() -> dict[str, Any]:
    schema = json.loads((REPO / "spec" / "results.schema.json").read_text(encoding="utf-8"))
    return {"$defs": schema["$defs"], "$ref": "#/$defs/case"}


def test_codes_are_the_documented_set() -> None:
    schema = json.loads((REPO / "spec" / "results.schema.json").read_text(encoding="utf-8"))
    assert set(EXAMPLES) | {"unknown"} == set(REASON_CODES)
    assert schema["$defs"]["case"]["properties"]["reason_code"]["enum"] == list(REASON_CODES)


@pytest.mark.parametrize("code", sorted(EXAMPLES))
def test_real_example_through_adapter_worker_runner_and_report(
    code: str,
    runs: dict[str, RunResults],
    legacy_runs: dict[str, RunResults],
    corpus: tuple[dict[str, Fixture], dict[str, Family]],
    tmp_path: Path,
) -> None:
    engine, fixture_id = EXAMPLES[code]
    fixtures, families = corpus
    fixture, family = fixtures[fixture_id], families[fixtures[fixture_id].family]
    recorded = _recorded(runs, engine, fixture_id)

    assert recorded.unsupported_code() == recorded.reason_code == code
    # The old report has no code and classifies by its exact legacy message.
    old = _recorded(legacy_runs, engine, fixture_id)
    assert old.reason_code is None and old.unsupported_code() == legacy_reason_code(old.reason) == code

    # The adapter states the same code for the same reason (classified at the source).
    reply = replay(_adapter(engine, tmp_path), fixture, family, [ChunkStrategy.parse("one")])
    assert reply == {
        "ok": True,
        "fixture_id": fixture_id,
        "supported": False,
        "reason": recorded.reason,
        "reason_code": code,
    }

    # The runner records it; the report case validates and round-trips with the raw reason intact.
    case = evaluate(fixture, family, reply)
    assert (case.status, case.reason, case.reason_code) == (Status.UNSUPPORTED, recorded.reason, code)
    record = case.to_dict()
    jsonschema.validate(record, _case_schema())
    assert record["reason"] == recorded.reason and record["reason_code"] == code
    assert CaseResult.from_dict(record).unsupported_code() == code


def test_llamacpp_missing_vocab_gguf_is_unavailable_assets(
    runs: dict[str, RunResults], corpus: tuple[dict[str, Fixture], dict[str, Family]], tmp_path: Path
) -> None:
    """The snapshot's DeepSeek-V4.1 refusal came from a failed GGUF conversion on the run host."""
    fixture_id = "deepseek/vllm-v41-text-before-parallel-calls"
    recorded = _recorded(runs, "llamacpp", fixture_id)
    fixtures, families = corpus
    fixture = fixtures[fixture_id]
    raw = ReplayInput.from_fixture(fixture, families[fixture.family])
    adapter = LlamaCppAdapter(gguf_dir=tmp_path)
    assert adapter.supports(raw.family, raw.model)  # the asset is the only obstacle
    error = recorded.reason.split(": ", 1)[1]  # the converter's last line, as recorded
    (tmp_path / f"{gguf_stem(raw.model)}.vocab.error.json").write_text(
        json.dumps({"stage": "convert", "error": error}), encoding="utf-8"
    )
    support = adapter.supports(raw.family, raw.model)
    assert (support.reason, support.code) == (recorded.reason, "unavailable_assets")
    assert recorded.unsupported_code() == "unavailable_assets"


def test_every_legacy_reason_classifies_like_the_adapter_that_wrote_it(
    legacy_runs: dict[str, RunResults], corpus: tuple[dict[str, Fixture], dict[str, Family]], tmp_path: Path
) -> None:
    """The legacy text fallback never guesses: it agrees with each adapter's own code for the same message."""
    fixtures, families = corpus
    compared: dict[str, int] = {}
    for engine, run in legacy_runs.items():
        adapter = _adapter(engine, tmp_path)
        for case in run.cases:
            if case.status is not Status.UNSUPPORTED:
                continue
            assert case.unsupported_code() != "unknown", (engine, case.fixture_id, case.reason)
            fixture = fixtures.get(case.fixture_id)
            if fixture is None:
                continue
            raw = ReplayInput.from_fixture(fixture, families.get(fixture.family))
            support = adapter.supports(raw.family, raw.model)
            support = adapter.supports_replay(raw) if support else support
            if not support and support.reason == case.reason:
                assert support.code == case.unsupported_code(), (engine, case.fixture_id)
                compared[engine] = compared.get(engine, 0) + 1
    assert set(compared) == set(legacy_runs)  # every engine of the snapshot contributed


def test_unknown_stays_unknown_and_recorded_codes_win() -> None:
    old = CaseResult.from_dict({"fixture_id": "f/a", "family": "f", "status": "unsupported", "checks": []})
    assert (old.reason, old.reason_code, old.unsupported_code()) == (None, None, "unknown")
    text = CaseResult("f/b", "f", Status.UNSUPPORTED, reason="no SGLang parser mapping, maybe")
    assert text.unsupported_code() == "unknown"  # near a known message is not a known message
    stated = CaseResult("f/c", "f", Status.UNSUPPORTED, reason="anything", reason_code="unavailable_assets")
    assert stated.unsupported_code() == "unavailable_assets"
    future = CaseResult.from_dict({**stated.to_dict(), "reason_code": "from_a_newer_version"})
    assert future.unsupported_code() == "unknown" and future.reason == "anything"
    assert CaseResult("f/d", "f", Status.PASS).unsupported_code() is None


@pytest.fixture(scope="module")
def matrix(runs: dict[str, RunResults], corpus: tuple[dict[str, Fixture], dict[str, Family]]) -> dict[str, Any]:
    fixtures, _ = corpus
    built = build_matrix(list(runs.values()))
    models = {i: f.models for i, f in fixtures.items()}
    info = {
        s: {"name": s, "models": sorted({m for f in fixtures.values() if f.family == s for m in f.models})}
        for s in built.families
    }
    data = matrix_json(built, info, models, verified_runs=built.engines)
    schema = json.loads((REPO / "spec" / "matrix.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, schema)
    check_version(data)
    return data


@pytest.mark.parametrize("code", sorted(EXAMPLES))
def test_lookup_explains_each_real_example(
    code: str, matrix: dict[str, Any], runs: dict[str, RunResults], corpus: tuple[dict[str, Fixture], dict[str, Family]]
) -> None:
    engine, fixture_id = EXAMPLES[code]
    fixtures, _ = corpus
    reason = _recorded(runs, engine, fixture_id).reason
    family, model = fixtures[fixture_id].family, fixtures[fixture_id].models[0]
    for query, scope in ((family, "family"), (model, "model")):
        (row,) = lookup(matrix, query, engine=engine)["cells"]
        assert row["scope"] == scope
        assert {"code": code, "reason": reason} in [
            {"code": x["code"], "reason": x["reason"]} for x in row["unsupported_reasons"]
        ]
        assert sum(x["count"] for x in row["unsupported_reasons"]) == row["counts"]["unsupported"]
    assert f"{code}: {reason}" in format_table(lookup(matrix, family, engine=engine))


def test_lookup_on_an_older_matrix_reports_unknown(matrix: dict[str, Any]) -> None:
    old = json.loads(json.dumps(matrix))
    old["schema_version"] = "1.3"
    for cell in old["cells"]:
        del cell["unsupported_reasons"]
        for row in cell.get("models", {}).values():
            del row["unsupported_reasons"]
    (row,) = lookup(old, "llama", engine="ollama")["cells"]
    assert row["unsupported_reasons"] == [{"code": "unknown", "reason": None, "count": row["counts"]["unsupported"]}]
    assert "no reason in this matrix" in format_table(lookup(old, "llama", engine="ollama"))
    (row,) = lookup(old, "llama", engine="vllm")["cells"]
    assert row["counts"].get("unsupported", 0) == 0 and row["unsupported_reasons"] == []


def test_lookup_maps_unrecognized_codes_to_unknown_and_rejects_bad_shapes(matrix: dict[str, Any]) -> None:
    data = json.loads(json.dumps(matrix))
    cell = next(c for c in data["cells"] if c["engine"] == "ollama" and c["family"] == "llama")
    cell["unsupported_reasons"][0]["code"] = "from_a_newer_version"
    (row,) = lookup(data, "llama", engine="ollama")["cells"]
    assert row["unsupported_reasons"][0]["code"] == "unknown"
    assert row["unsupported_reasons"][0]["reason"] == cell["unsupported_reasons"][0]["reason"]
    for bad in ({"code": 1, "reason": None, "count": 1}, {"code": "unknown", "reason": None, "count": 0}):
        cell["unsupported_reasons"] = [bad]
        with pytest.raises(LookupFailure, match="unsupported_reasons"):
            check_version(data)
    cell["unsupported_reasons"] = []  # disagrees with counts.unsupported
    with pytest.raises(LookupFailure, match="unsupported_reasons"):
        check_version(data)
