"""When each engine version we have published results for came out.

A run date says when we tested, not how old the engine was. Release dates are the first
upload to PyPI (Ollama: the GitHub release), commit dates the committer date on GitHub (both UTC). Add a row with every
pin bump; ``tests/core/test_disputes.py`` fails without one.
"""

from __future__ import annotations

VERSION_DATES: dict[str, dict[str, tuple[str, str]]] = {
    "vllm": {
        "0.30.0": ("release", "2026-09-22"),
        "0.34.0": ("release", "2026-11-16"),
        "0.35.0": ("release", "2026-12-08"),
        "0.36.0": ("release", "2026-12-25"),
    },
    "vllm_rust": {
        "0.35.0": ("release", "2026-12-08"),
        "0.36.0": ("release", "2026-12-25"),
    },
    "sglang": {
        "0.5.20": ("release", "2026-09-18"),
        "1.0.0": ("release", "2026-12-01"),
        "1.0.1": ("release", "2026-12-19"),
    },
    "llamacpp": {"a25c9865": ("commit", "2026-09-25")},
    "ollama": {"7af39318": ("commit", "2026-09-24"), "0.40.26": ("release", "2026-12-24")},
    "transformers": {"5.17.0": ("release", "2026-09-09"), "5.27.1": ("release", "2026-12-11")},
    "mlx_lm": {"0.32.2": ("release", "2026-10-16")},
}
"""Engine -> version as results files record it -> (``release`` or ``commit``, date)."""


def version_date(engine: str, version: str) -> tuple[str, str] | None:
    """``(kind, YYYY-MM-DD)`` for a known version, else None. Never guessed."""
    return VERSION_DATES.get(engine, {}).get(version)
