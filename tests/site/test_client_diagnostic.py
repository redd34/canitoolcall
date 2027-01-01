"""Run examples/client_diagnostic.py against a matrix built from the committed December snapshot, offline."""

from __future__ import annotations

import json
import runpy
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from canitoolcall.matrix import render_site

ROOT = Path(__file__).resolve().parents[2]
example = runpy.run_path(str(ROOT / "examples" / "client_diagnostic.py"))
diagnose, same_version, main = example["diagnose"], example["same_version"], example["main"]
ERROR = "Tool call could not be parsed."


@pytest.fixture(scope="module")
def matrix(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    # The snapshot can be older than the corpus. That check has its own tests (test_matrix.py); these are about a match.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("canitoolcall.matrix._digest_matches", lambda run, corpus: True)
        render_site(ROOT / "results" / "2026-12-17", out)
    return out / "matrix.json"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the example must not fetch anything here")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def run(matrix: Path, model: str, engine: str, version: str | None = None) -> Any:
    return diagnose(ERROR, engine=engine, model=model, matrix=str(matrix), engine_version=version)


def link(found: Any) -> Path:
    url = found.data["cell"]["url"]
    assert url.startswith("file://") and "/models/" in url
    path = Path(urllib.request.url2pathname(urlsplit(url).path))
    assert path.is_file()
    return path


def test_failing_direct_evidence_links_the_model_page(matrix: Path) -> None:
    found = run(matrix, "deepseek-ai/DeepSeek-V3.2", "llamacpp", "a25c9865f00d")
    cell = found.data["cell"]
    assert found.outcome == "fail" and cell["evidence"]["basis"] == "direct"
    assert found.text.startswith(ERROR + "\n")
    assert f"{cell['counts']['fail']} replayed fixtures failed" in found.text
    assert "matches the tested pin a25c9865" in found.text and found.data["version_matches"] is True
    page = link(found).read_text(encoding="utf-8")
    assert "Matching fixtures" in page and "deepseek/v32-" in page


def test_passing_shared_evidence_says_it_is_not_this_model(matrix: Path) -> None:
    found = run(matrix, "mistralai/Devstral-Small-2-24B-Instruct-2512", "llamacpp")
    assert found.outcome == "pass" and found.data["cell"]["evidence"]["basis"] == "shared"
    assert "Shared-format evidence only" in found.text
    assert "not mistralai/Devstral-Small-2-24B-Instruct-2512" in found.text
    assert "Your engine version is unknown" in found.text and found.data["version_matches"] is None
    link(found)


def test_disputed_results_give_no_verdict(matrix: Path) -> None:
    found = run(matrix, "deepseek-ai/DeepSeek-V3.1-Terminus", "ollama")
    assert found.outcome == "disputed" and "no verdict" in found.text
    assert "does not describe `ollama run`" in found.text and "parser passed" not in found.text


def test_disputed_results_beside_a_verdict_are_mentioned(matrix: Path) -> None:
    found = run(matrix, "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "vllm")
    assert found.outcome == "fail" and "2 more results are disputed and not counted" in found.text


@pytest.mark.parametrize("model", ["Devstral-Small-2-24B-Instruct-2512", "Magistral-Small-2509"])
def test_ollama_models_without_a_built_in_parser_get_no_shared_pass(matrix: Path, model: str) -> None:
    assert run(matrix, f"mistralai/{model}", "ollama").outcome == "disputed"


def test_repo_with_the_same_template_is_not_called_the_tested_model(matrix: Path) -> None:
    found = run(matrix, "Qwen/Qwen3-14B", "vllm", "0.34.0")
    assert found.outcome == "fail" and "replay of Qwen/Qwen3-0.6B on vllm" in found.text
    assert "the scored fixtures came from Qwen/Qwen3-0.6B, not Qwen/Qwen3-14B." in found.text


def test_unsupported_says_no_scored_replay(matrix: Path) -> None:
    found = run(matrix, "deepseek-ai/DeepSeek-V3.2", "mlx_lm", "0.31.0")
    assert found.outcome == "unsupported" and "no scored replay" in found.text
    assert "You run 0.31.0 but this result is for 0.32.2" in found.text and found.data["version_matches"] is False
    assert "Recorded reason" in link(found).read_text(encoding="utf-8")


@pytest.mark.parametrize("model", ["org/Not-A-Model", "deepseek", ""])
def test_unknown_model_does_not_guess(matrix: Path, model: str) -> None:
    found = run(matrix, model, "vllm")
    assert found.outcome == "unknown_model" and not found.data
    assert "has no record of the model" in found.text and "deepseek-ai/" not in found.text


def test_unknown_engine_and_missing_cell(matrix: Path, tmp_path: Path) -> None:
    assert run(matrix, "deepseek-ai/DeepSeek-V3.2", "my-engine").outcome == "unknown_engine"
    data = json.loads(matrix.read_text(encoding="utf-8"))
    data["cells"] = [c for c in data["cells"] if not (c["engine"] == "vllm" and c["family"] == "deepseek")]
    edited = tmp_path / "matrix.json"
    edited.write_text(json.dumps(data), encoding="utf-8")
    found = run(edited, "deepseek-ai/DeepSeek-V3.2", "vllm")
    assert found.outcome == "no_replay" and "no replay of deepseek-ai/DeepSeek-V3.2 on vllm" in found.text


def test_unverified_run_gives_no_model_verdict(matrix: Path, tmp_path: Path) -> None:
    data = json.loads(matrix.read_text(encoding="utf-8"))
    for cell in data["cells"]:
        cell["fixtures_digest_matches"] = False
        cell.pop("models", None)
    edited = tmp_path / "matrix.json"
    edited.write_text(json.dumps(data), encoding="utf-8")
    found = run(edited, "deepseek-ai/DeepSeek-V3.2", "llamacpp")
    assert found.outcome == "family_only" and "gives no verdict for this model" in found.text
    assert "/models/" not in found.text


def test_unavailable_matrix_degrades_to_the_bare_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("network is unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    sources = [tmp_path / "missing.json", bad, "https://example.invalid/matrix.json"]
    for source in sources:
        found = diagnose(ERROR, engine="vllm", model="Qwen/Qwen3-8B", matrix=str(source))
        assert (found.text, found.outcome) == (ERROR, "unavailable")


@pytest.mark.parametrize(
    ("running", "pin", "same"),
    [
        ("0.34.0+cu128", "0.34.0", True),
        ("v1.0.0", "1.0.0", True),
        ("a25c9865f00d", "a25c9865", True),
        ("0.34", "0.34.0", False),
        ("1.0.0rc1", "1.0.0", False),
        ("a25c986", "b25c9865", False),
    ],
)
def test_version_comparison(running: str, pin: str, same: bool) -> None:
    assert same_version(running, pin) is same


def test_cli_json(matrix: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["Qwen/Qwen3-8B", "--engine", "vllm", "--matrix", str(matrix), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["outcome"] == printed["data"]["cell"]["status"] and printed["text"].startswith(ERROR)
