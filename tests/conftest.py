"""Shared pytest configuration for the canitoolcall test suite (core-owned).

Engine tests: mark a test ``@pytest.mark.engine("vllm")`` and use the
``engine_python`` fixture. The test is skipped unless that engine's isolated
interpreter exists (``$CANITOOLCALL_<ENGINE>_PYTHON`` or ``.venvs/<engine>``),
so ``uv run pytest`` stays green on a fresh checkout. ``--engine vllm`` runs
only that engine's marked tests (the nightly warm jobs do this).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from canitoolcall.adapters import ENGINES, PYTHON_ENV, engine_python
from canitoolcall.fixtures import repo_root

DATA = Path(__file__).parent / "core" / "data"
CORE_TESTS = Path(__file__).parent / "core"
REFERENCE_ADAPTER = "reference_adapter:ReferenceAdapter"
"""Adapter spec of the pure-Python test adapter in tests/core/reference_adapter.py."""

# Core test helpers (reference_adapter, core_corpus) are plain modules next to
# the tests; --import-mode=importlib does not put their directory on sys.path.
if str(CORE_TESTS) not in sys.path:
    sys.path.insert(0, str(CORE_TESTS))


def _engine_interpreter(engine: str) -> Path | None:
    """The engine's isolated interpreter, or None when it is not set up."""
    py = engine_python(engine, repo_root())
    explicit = os.environ.get(PYTHON_ENV.format(ENGINE=engine.upper()))
    if not explicit and py == Path(sys.executable):
        return None
    return py if py.exists() else None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--engine",
        choices=sorted(ENGINES),
        help="run only the tests marked @pytest.mark.engine(<this engine>) (nightly warm jobs use this)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if only := config.getoption("engine"):
        keep, drop = [], []
        for item in items:
            marker = item.get_closest_marker("engine")
            (keep if marker is not None and marker.args[0] == only else drop).append(item)
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
    for item in items:
        marker = item.get_closest_marker("engine")
        if marker is None:
            continue
        engine = marker.args[0]
        if _engine_interpreter(engine) is None:
            item.add_marker(pytest.mark.skip(reason=f"{engine} env not set up (run scripts/engines/{engine}.sh)"))


@pytest.fixture
def engine_python_for(request: pytest.FixtureRequest) -> Path:
    """Interpreter for the engine named by the test's ``engine`` marker."""
    marker = request.node.get_closest_marker("engine")
    assert marker is not None, "engine_python_for requires @pytest.mark.engine(<name>)"
    py = _engine_interpreter(marker.args[0])
    assert py is not None
    return py


@pytest.fixture
def sample_fixtures_dir() -> Path:
    """Fixtures root holding the rendered Qwen3 sample (see core/data/make_sample.py)."""
    return DATA / "fixtures"


@pytest.fixture
def reference_env() -> dict[str, str]:
    """Worker environment that makes the reference test adapter importable."""
    return {"PYTHONPATH": str(CORE_TESTS)}


@pytest.fixture
def reference_adapter_spec() -> str:
    """``module:Class`` spec of the reference adapter (importable in-process and in workers)."""
    return REFERENCE_ADAPTER
