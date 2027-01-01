"""Lookup name resolution (E06): engine aliases, loose model names, ambiguity, runtime tags and quantized names."""

from __future__ import annotations

import json
import re
import ssl
import urllib.error
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from canitoolcall.adapters import ENGINES, engine_name
from canitoolcall.cli import EXIT_ERROR, EXIT_OK, _engine_arg, main
from canitoolcall.lookup import LookupFailure, check_version, format_table, load_matrix, lookup, resolve
from canitoolcall.matrix import ALIAS_FIELDS, _family_info, _load_corpus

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
        ("llama-server", "llamacpp"),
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
        "note",  # this matrix has no per-model rows
    }
    assert result["note"] == "A family row covers the whole family. It gives no verdict for this model."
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
    with pytest.raises(LookupFailure, match="no recorded results for any other app, but `canitoolcall probe` can test"):
        lookup(_doc(), "beta", "lmstudio")  # never answered as llama.cpp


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


def test_partial_family_name_says_it_is_not_a_verdict_on_a_model() -> None:
    caveat = "'gamm' only partly matches a name, so these rows cover the whole gamma family."
    result = lookup(_doc(), "gamm")
    assert result["matched_by"] == "partial match" and result["note"].startswith(caveat)
    text = format_table(result)
    assert caveat in text and text.index(caveat) < text.index("ENGINE")  # read before any status
    for exact in ("gamma", "org/Beta-3B-Instruct"):
        assert "only partly matches" not in format_table(lookup(_doc(), exact))


def test_part_of_a_model_name_gets_candidates_and_no_family_verdict() -> None:
    with pytest.raises(LookupFailure) as info:
        lookup(_doc(), "beta-3b-inst")
    assert "no verdict to show. Pass one of these Hugging Face repo IDs: org/Beta-3B-Instruct;" in str(info.value)


def test_unknown_model() -> None:
    with pytest.raises(LookupFailure, match=r"unknown family or model 'delta-9b'.*Not covered"):
        lookup(_doc(), "delta-9b")


NAMES_DOC = {
    **_doc(),
    "families": sorted(_load_corpus(None).families),
    "family_info": _family_info(_load_corpus(None)),
    "cells": [],
}
RELATIVES = "Tested relatives, not a result for this model: "
CANDIDATES = "Candidates only, not an answer: "
PART = "only part of a model name"


@pytest.mark.parametrize(
    ("query", "says", "first"),
    [
        # Names from public issues, Hugging Face and Ollama. None of them has a result of its own.
        ("qwen3.8", PART, "Qwen/Qwen3.8-27B"),
        ("devstral-small-2", PART, "mistralai/Devstral-Small-2-24B-Instruct-2512"),
        ("mistral-small3.2", PART, "mistralai/Mistral-Small-3.2-24B-Instruct-2506"),
        ("llama3.1", PART, "meta-llama/Llama-3.1-8B-Instruct"),
        ("gemma4:26b", CANDIDATES, "google/gemma-4-26B-A4B-it"),
        ("gpt-oss:20b", CANDIDATES, "openai/gpt-oss-20b"),
        ("unsloth/gpt-oss-20b", CANDIDATES, "openai/gpt-oss-20b"),
        ("meta-llama/Meta-Llama-3.1-8B-Instruct", CANDIDATES, "meta-llama/Llama-3.1-8B-Instruct"),
        ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", CANDIDATES, "meta-llama/Llama-3.1-8B-Instruct"),
        ("bartowski/google_gemma-4-26B-A4B-it-GGUF", CANDIDATES, "google/gemma-4-26B-A4B-it"),
        ("Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", CANDIDATES, "Qwen/Qwen3.6-35B-A3B"),
        ("unsloth/Qwen3.6-35B-A3B-GGUF", CANDIDATES, "Qwen/Qwen3.6-35B-A3B"),
        ("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M", CANDIDATES, "Qwen/Qwen3-8B"),
        ("Qwen/Qwen3-4B", RELATIVES, "Qwen/Qwen3-4B-Instruct-2507"),
        ("https://huggingface.co/Qwen/Qwen3-4B", RELATIVES, "Qwen/Qwen3-4B-Instruct-2507"),
        ("google/gemma-4-E4B-it", RELATIVES, "google/gemma-4-12B-it"),
        ("qwen3:14b", RELATIVES, "Qwen/Qwen3-0.6B"),
        ("deepseek-r1", "Not covered", None),
        ("unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "Not covered", None),
        ("mlx-community/Kimi-Linear-48B-A3B-Instruct-8bit", "Not covered", None),
        ("qwen4:35b-a3b", CANDIDATES, "Qwen/Qwen4-35B-A3B"),
        ("qwen2.5", "Not covered", None),
        ("gpt-oss-safeguard-20b", RELATIVES, "openai/gpt-oss-20b"),
        ("https://ollama.com/library/qwen3", RELATIVES, "Qwen/Qwen3-0.6B"),
        ("https://huggingface.co/Qwen", "Not covered", None),
        ("mistral-medium-5", "Not covered", None),
        # A hyphen or underscore can stand for the version dot. The list must include the tested model.
        ("llama-3-1", PART, "meta-llama/Llama-3.1-8B-Instruct"),
        ("minimax-m2-5-GGUF", CANDIDATES, "MiniMaxAI/MiniMax-M2.5"),
        ("glm-4-5:latest", CANDIDATES, "zai-org/GLM-4.5"),
        ("qwen3.8b", RELATIVES, "Qwen/Qwen3.8-27B"),  # never the reverse: this is not Qwen3-8B
        ("qwen3-17b", RELATIVES, "Qwen/Qwen3-0.6B"),
    ],
)
def test_names_people_type_get_a_labelled_pointer(query: str, says: str, first: str | None) -> None:
    with pytest.raises(LookupFailure) as info:
        resolve(NAMES_DOC, query)  # no alias table: the names alone must never pick a model
    message = str(info.value)
    assert says in message
    assert "looks like a runtime tag" not in message or ":" in query.removeprefix("https:")
    if first is None:
        assert not any(m in message for meta in NAMES_DOC["family_info"].values() for m in meta["models"])
        assert "pass" not in message.lower()  # no advice to try another ID
    else:
        assert f": {first}" in message


@pytest.mark.parametrize(
    "query", ["https://huggingface.co/Qwen/Qwen3.5-9B", "hf.co/Qwen/Qwen3.5-9B/tree/main", "qwen3.5-9b"]
)
def test_other_spellings_of_a_tested_repo(query: str) -> None:
    assert resolve(NAMES_DOC, query)[2] == "Qwen/Qwen3.5-9B"


DOTTED = sorted({m for meta in NAMES_DOC["family_info"].values() for m in meta["models"] if "." in m})


@pytest.mark.parametrize("separator", "-_")
@pytest.mark.parametrize("repo", DOTTED)
def test_a_separator_can_stand_for_the_version_dot(repo: str, separator: str) -> None:
    spelled = repo.replace(".", separator)
    assert resolve(NAMES_DOC, spelled)[1:] == ("model name", repo)
    assert resolve(NAMES_DOC, spelled.rsplit("/", 1)[-1].lower())[1:] == ("model name", repo)


def _alias_doc() -> dict[str, Any]:
    doc = _doc()
    counts = {"pass": 2, "soft_pass": 0, "fail": 1, "error": 0, "unsupported": 1}
    none = dict.fromkeys(counts, 0)
    for cell in doc["cells"]:
        if cell["family"] == "beta":
            cell["models"] = {
                "org/Beta-3B": {
                    "status": "fail",
                    "counts": counts,
                    "pass_rate": 2 / 3,
                    "failing_fixtures": ["beta/one"],
                    "evidence": {
                        "basis": "direct",
                        "reference_models": ["org/Beta-3B"],
                        "direct": counts,
                        "shared": none,
                    },
                }
            }
    doc["aliases"] = [
        {
            **dict.fromkeys(ALIAS_FIELDS, "0" * 64),
            "repo": "org/Beta-9B",
            "model": "org/Beta-3B",
            "basis": "same_template",
        }
    ]
    check_version(doc)
    return doc


@pytest.mark.parametrize("query", ["org/Beta-9B", "beta-9b", "https://huggingface.co/org/Beta-9B"])
def test_alias_answers_with_shared_evidence(query: str) -> None:
    result = lookup(_alias_doc(), query, "vllm")
    assert (result["matched_by"], result["model"]) == ("same template", "org/Beta-3B")
    assert result["alias"]["repo"] == "org/Beta-9B" and set(result["alias"]) == set(ALIAS_FIELDS)
    (cell,) = result["cells"]
    assert cell["evidence"]["basis"] == "shared" and not any(cell["evidence"]["direct"].values())
    assert cell["evidence"]["shared"] == cell["counts"]
    assert cell["evidence"]["reference_models"] == ["org/Beta-3B"]
    assert "org/Beta-9B was not tested." in result["note"]
    assert "asked for org/Beta-9B, same template" in unquote(cell["report_url"])
    text = format_table(result)
    assert text.index("org/Beta-9B was not tested.") < text.index("ENGINE")
    assert lookup(_alias_doc(), "org/Beta-3B", "vllm")["cells"][0]["evidence"]["basis"] == "direct"


@pytest.mark.parametrize("query", ["beta:9b", "someone/Beta-9B", "Beta-9B-GGUF"])
def test_alias_needs_the_exact_repo(query: str) -> None:
    with pytest.raises(LookupFailure, match="Candidates only, not an answer: org/Beta-9B"):
        lookup(_alias_doc(), query)


def test_alias_names_take_a_separator_for_the_dot_and_are_offered_for_part_of_a_name() -> None:
    doc = _alias_doc()
    doc["aliases"][0]["repo"] = "org/Beta2.5-9B"
    result = lookup(doc, "beta2-5-9b", "vllm")
    assert result["alias"]["repo"] == "org/Beta2.5-9B" and result["matched_by"] == "same template"
    with pytest.raises(LookupFailure, match=r"only part of a model name.*: org/Beta2\.5-9B; or beta for"):
        lookup(doc, "beta2.5")
    doc["aliases"].append({**doc["aliases"][0], "repo": "org/Beta2-5-9B"})
    assert lookup(doc, "beta2-5-9b", "vllm")["alias"]["repo"] == "org/Beta2-5-9B"  # the exact name wins
    doc["aliases"][1]["repo"] = "mirror/Beta2.5-9B"
    with pytest.raises(LookupFailure, match=r"mirror/Beta2\.5-9B, org/Beta2\.5-9B"):  # two repos: never picks one
        lookup(doc, "beta2-5-9b")


def test_malformed_aliases_are_rejected() -> None:
    for bad in ({}, [1], [{"repo": "a/b"}]):
        with pytest.raises(LookupFailure, match="invalid aliases"):
            check_version({**_doc(), "aliases": bad})


def test_failing_fixtures_are_listed() -> None:
    doc = _alias_doc()
    result = lookup(doc, "org/Beta-3B", "vllm")
    assert result["cells"][0]["failing_fixtures"] == ["beta/one"]
    assert "Failing on vllm: beta/one\n" in format_table(result) + "\n"
    for cell in doc["cells"]:
        for row in cell.get("models", {}).values():
            row["counts"]["fail"] = 3
    assert "Failing on vllm: beta/one (and 2 more)" in format_table(lookup(doc, "org/Beta-3B", "vllm"))
    assert lookup(doc, "beta", "vllm")["cells"][0]["failing_fixtures"] is None  # unknown, not none


def test_committed_aliases_match_the_corpus() -> None:
    """Offline: each row names a pinned reference model, and no row shadows a tested model."""
    corpus = _load_corpus(None)
    pins = {(m.repo, m.revision) for fam in corpus.families.values() for m in fam.reference_models}
    tested = {m for fx in corpus.fixtures.values() for m in fx.models}
    repos = [a["repo"] for a in corpus.aliases]
    assert repos and len({r.lower() for r in repos}) == len(repos)
    for a in corpus.aliases:
        assert set(a) == set(ALIAS_FIELDS) and a["basis"] == "same_template"
        assert (a["model"], a["model_revision"]) in pins and a["model"] in tested and a["repo"] not in tested
        assert all(re.fullmatch("[0-9a-f]{64}", a[k]) for k in ALIAS_FIELDS if k.endswith("sha256"))
        assert re.fullmatch("[0-9a-f]{40}", a["revision"])


@pytest.mark.parametrize(("code", "hinted"), [(20, True), (10, False), (62, False)])  # no issuer, expired, wrong host
def test_only_a_missing_issuer_gets_the_certificate_hint(
    code: int, hinted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        error = ssl.SSLCertVerificationError(1, "certificate verify failed")
        error.verify_code = code
        raise urllib.error.URLError(error)

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(LookupFailure, match=r"cannot read .*certificate verify failed") as info:
        load_matrix("https://example.invalid/matrix.json")
    assert ("CA certificates" in str(info.value)) is hinted


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps(_doc()), encoding="utf-8")
    assert main(["lookup", "beta-3b", "--engine", "llama.cpp", "--json", "--matrix", str(path)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["model"] == "org/Beta-3B" and result["engine_alias"]["engine"] == "llamacpp"
    assert main(["lookup", "beta:3b", "--matrix", str(path)]) == EXIT_ERROR
    assert "Candidates only, not an answer: org/Beta-3B" in capsys.readouterr().err
