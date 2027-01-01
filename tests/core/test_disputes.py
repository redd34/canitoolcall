"""The committed disputed list, its loader, and the pin dates shown beside results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from canitoolcall.adapters import ENGINES, adapter_class
from canitoolcall.disputes import ANY_ENGINE, Dispute, headline, load_disputes
from canitoolcall.fixtures import Fixture, load_fixtures
from canitoolcall.pins import version_date
from canitoolcall.results import Status

PASS, SOFT, FAIL, NONE = Status.PASS, Status.SOFT_PASS, Status.FAIL, Status.UNSUPPORTED


@pytest.fixture(scope="module")
def corpus() -> dict[str, Fixture]:
    return {f.id: f for f in load_fixtures()}


def _pinned(engine: str) -> str:
    """The pin as results files record it: commits are cut to 8 characters."""
    pin = adapter_class(engine).pinned_version
    return pin[:8] if re.fullmatch(r"[0-9a-f]{40}", pin) else pin


@pytest.mark.parametrize("dispute", load_disputes(), ids=lambda d: d.id)
def test_committed_dispute_names_real_things(dispute: Dispute, corpus: dict[str, Fixture]) -> None:
    assert dispute.fixtures <= corpus.keys()
    shared = {m for f in corpus.values() for m in f.models[1:]}
    assert dispute.models <= shared, "a models entry only affects shared cases, and these models have none"
    if dispute.engine != ANY_ENGINE:
        assert dispute.engine in ENGINES
        # An entry may name only older versions when its cases are unsupported at the pin: there is nothing to dispute.
        # Only Ollama: llama.cpp's support depends on files that may be missing here.
        # The two settled entries dispute a route the adapter no longer replays (harnesses/ollama/routes.json).
        scored_at_pin = (
            dispute.engine != "ollama"
            or not dispute.fixtures
            or (
                dispute.id not in ("ollama-qwen3-route", "ollama-deepseek-v31-route")
                and any(
                    adapter_class("ollama")().supports(corpus[i].family, corpus[i].reference_model)
                    for i in dispute.fixtures
                )
            )
        )
        assert not scored_at_pin or _pinned(dispute.engine) in dispute.engine_versions, (
            f"the {dispute.engine} pin moved: check whether the dispute still holds there, then add the version or "
            "remove the entry"
        )


def test_ollama_route_disputes_cover_every_fixture_of_a_model(corpus: dict[str, Fixture]) -> None:
    """The wrong route affects a whole model, so a new fixture for it must join the entry."""
    for dispute in load_disputes():
        if dispute.engine == "ollama" and dispute.fixtures:
            references = {corpus[i].reference_model for i in dispute.fixtures}
            assert dispute.fixtures == {i for i, f in corpus.items() if f.reference_model in references}, dispute.id


@pytest.mark.parametrize("engine", ENGINES)
def test_every_pin_has_a_version_date(engine: str) -> None:
    known = version_date(engine, _pinned(engine))
    assert known is not None, f"add {engine} {_pinned(engine)} to VERSION_DATES in src/canitoolcall/pins.py"
    assert known[0] in ("release", "commit") and re.fullmatch(r"20\d\d-\d\d-\d\d", known[1])


GOOD = {"id": "x", "engine": "vllm", "engine_versions": ["1"], "fixtures": ["a/b"], "reason": "r", "url": "https://e.x"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reason": " "}, "reason must be"),
        ({"url": "http://e.x"}, "https link"),
        ({"fixtures": []}, "either fixtures or models"),
        ({"models": ["org/m"]}, "either fixtures or models"),
        ({"fixtures": ["a/b", "a/b"]}, "duplicates"),
        ({"engine_versions": []}, "engine_versions is required"),
        ({"engine": "*"}, "engine_versions is required"),
        ({"fixture": ["a/b"]}, "unknown field 'fixture'"),
    ],
)
def test_loader_names_the_unusable_entry(tmp_path: Path, change: dict[str, object], message: str) -> None:
    path = tmp_path / "disputed.json"
    path.write_text(json.dumps({"disputes": [{**GOOD, **change}]}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"dispute 'x': .*{message}"):
        load_disputes(path)


@pytest.mark.parametrize(
    ("counted", "disputed", "expected"),
    [
        ([PASS], [], (PASS, False)),
        ([PASS], [PASS], (PASS, False)),
        ([PASS, FAIL], [FAIL], (FAIL, False)),
        ([PASS], [FAIL], (NONE, True)),  # never a pass because the failures are contested
        ([PASS], [SOFT], (NONE, True)),
        ([], [PASS], (NONE, True)),  # nor a pass that rests on contested cases
        ([], [], (NONE, False)),
    ],
)
def test_headline_is_withheld_when_disputes_would_change_it(
    counted: list[Status], disputed: list[Status], expected: tuple[Status, bool]
) -> None:
    assert headline(counted, disputed) == expected
