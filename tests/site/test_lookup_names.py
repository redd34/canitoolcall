"""Lookup name resolution (E06): engine aliases, loose model names, ambiguity, runtime tags and quantized names."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from canitoolcall.adapters import ENGINES, engine_name
from canitoolcall.cli import EXIT_ERROR, EXIT_OK, _engine_arg, main
from canitoolcall.lookup import LookupFailure, format_table, lookup

ENGINE_NAMES = ["vllm", "llamacpp", "mlx_lm", "transformers"]


def _doc() -> dict[str, Any]:
    cell = {
        "family": "beta",
        "status": "pass",
        "counts": {"pass": 1},
        "pass_rate": 1.0,
        "run_at": "2026-01-01T00:00:00Z",
    }
    return {
        "schema_version": "1.4",
        "families": ["alpha", "beta", "gamma"],
        "family_info": {
            "alpha": {"name": "Alpha", "models": ["org/Alpha-7B", "mirror/Alpha-7B"]},
            "beta": {"name": "Beta", "models": ["org/Beta-3B"]},
            "gamma": {"name": "Gamma", "models": ["org/Beta-3B-Instruct", "org/Gamma-2B-FP8"]},
        },
        "engines": [{"name": e} for e in ENGINE_NAMES],
        "cells": [
            {**cell, "family": f, "engine": e, "engine_version": "1.0", "page": f"cells/{e}/1.0/{f}.html"}
            for e in ENGINE_NAMES
            for f in ("beta", "gamma")
        ],
    }


def _refused(query: str) -> str:
    with pytest.raises(LookupFailure) as info:
        lookup(_doc(), query)
    message = str(info.value)
    assert "keyed by Hugging Face repo ID" in message
    return message


@pytest.mark.parametrize(
    ("alias", "engine"),
    [
        ("llama.cpp", "llamacpp"),
        ("llama-cpp", "llamacpp"),
        ("llama_cpp", "llamacpp"),
        ("mlx-lm", "mlx_lm"),
        ("mlx", "mlx_lm"),
        ("hf", "transformers"),
        ("huggingface", "transformers"),
    ],
)
def test_engine_alias_resolves_and_is_reported(alias: str, engine: str) -> None:
    assert engine_name(alias) == engine
    assert _engine_arg(alias) == engine  # `run --engine` takes the same aliases
    result = lookup(_doc(), "beta", alias)
    assert [c["engine"] for c in result["cells"]] == [engine]
    assert result["engine_alias"] == {"query": alias, "engine": engine}
    assert f"Engine {alias!r} resolved to {engine}" in format_table(result)


@pytest.mark.parametrize("engine", [None, "vllm", "VLLM", "mlx_lm", "LlamaCpp"])
def test_exact_names_keep_the_previous_answer(engine: str | None) -> None:
    result = lookup(_doc(), "org/Beta-3B", engine)
    assert set(result) == {
        "query",
        "family",
        "matched_by",
        "model",
        "schema_version",
        "cells",
        "generated_at",
        "freshness_checked_at",
        "stale_after_hours",
        "unavailable_engines",
    }
    assert result["model"] == "org/Beta-3B"
    assert "resolved" not in format_table(result)


def test_unknown_engine_names() -> None:
    assert all(engine_name(e) == e for e in ENGINES)
    assert engine_name("LlamaCpp") == "llamacpp"
    assert engine_name("llama") is None and engine_name("") is None
    with pytest.raises(LookupFailure, match="unknown engine 'llama'"):
        lookup(_doc(), "beta", "llama")
    with pytest.raises(LookupFailure, match="unknown engine 'ollama'"):  # registry engine, absent from this matrix
        lookup(_doc(), "beta", "ollama")


@pytest.mark.parametrize("query", ["beta-3b", "BETA-3B", "ORG/beta-3b"])
def test_case_insensitive_or_orgless_unique_model_states_the_repo(query: str) -> None:
    result = lookup(_doc(), query)
    assert (result["family"], result["matched_by"], result["model"]) == ("beta", "model name", "org/Beta-3B")
    assert f"Model query for org/Beta-3B (resolved from {query!r})" in format_table(result)


def test_ambiguous_names_list_candidate_repos() -> None:
    with pytest.raises(LookupFailure, match="several models") as within:
        lookup(_doc(), "alpha-7b")  # two orgs publish the same name in one family
    assert "mirror/Alpha-7B, org/Alpha-7B" in str(within.value)
    with pytest.raises(LookupFailure, match="several families") as across:
        lookup(_doc(), "beta-3")
    assert "org/Beta-3B, org/Beta-3B-Instruct" in str(across.value)


@pytest.mark.parametrize("query", ["beta:3b", "beta:latest", "hf.co/someone/Beta-3B-GGUF:Q4_K_M"])
def test_ollama_tags_are_refused_with_candidates(query: str) -> None:
    message = _refused(query)
    assert "runtime tag" in message
    assert "Candidates only, not an answer: org/Beta-3B" in message


@pytest.mark.parametrize(
    "query",
    ["someone/Beta-3B-GGUF", "Beta-3B-Q4_K_M.gguf", "mlx-community/Beta-3B-4bit", "Beta-3B-AWQ", "Beta-3B-IQ2_XXS"],
)
def test_quantized_names_are_refused_with_candidates(query: str) -> None:
    message = _refused(query)
    assert "quantized or converted build" in message
    assert "Candidates only, not an answer: org/Beta-3B" in message


def test_refusal_without_near_repo_has_no_candidates() -> None:
    assert "Candidates" not in _refused("zeta:7b")
    assert "Candidates" not in _refused("Zeta-7B-GGUF")


def test_exact_repo_with_a_quantization_word_still_resolves() -> None:
    assert lookup(_doc(), "org/Gamma-2B-FP8")["model"] == "org/Gamma-2B-FP8"


def test_partial_match_says_it_is_not_a_verdict_on_the_model() -> None:
    caveat = "'beta-3b-inst' only partly matches a name, so these rows cover the whole gamma family."
    text = format_table(lookup(_doc(), "beta-3b-inst"))
    assert caveat in text and text.index(caveat) < text.index("ENGINE")  # read before any status
    for exact in ("gamma", "org/Beta-3B-Instruct"):
        assert "only partly matches" not in format_table(lookup(_doc(), exact))


def test_unknown_model() -> None:
    with pytest.raises(LookupFailure, match="unknown family or model 'delta-9b'"):
        lookup(_doc(), "delta-9b")


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps(_doc()), encoding="utf-8")
    assert main(["lookup", "beta-3b", "--engine", "llama.cpp", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "org/Beta-3B" and result["engine_alias"]["engine"] == "llamacpp"
    assert main(["lookup", "beta:3b", "--matrix", str(path)]) == EXIT_ERROR
    assert "Candidates only, not an answer: org/Beta-3B" in capsys.readouterr().err
