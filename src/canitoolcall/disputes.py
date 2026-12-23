"""Results we publish but do not stand behind (``disputed.json``).

A dispute says that a replay verdict may not describe what a user of that engine
gets: the harness took another route than the server, or it is unverified that the
model writes the input at all. Disputed cases stay visible with their reason, but
never count toward a status, a count or a rate.

An entry names either

* ``fixtures``: these cases on ``engine``, for every model that uses them, or
* ``models``: these models' *shared* cases on ``engine``. The replay is fine for the
  model it ran as, but not as evidence about the model named here.

``engine`` is a registry name with the ``engine_versions`` the evidence was checked
at, so a dispute never outlives a pin by accident. ``"*"`` means every engine and
version, for disputes about the fixture itself.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from canitoolcall.results import Status, worst_status

DISPUTES_FILE = Path(__file__).resolve().parent / "disputed.json"
ANY_ENGINE = "*"
SCORED: tuple[Status, ...] = (Status.PASS, Status.SOFT_PASS, Status.FAIL)
"""Parser verdicts. Only these can be disputed: harness errors and unsupported cases claim nothing."""


@dataclass(frozen=True)
class Dispute:
    id: str
    engine: str
    engine_versions: tuple[str, ...]
    fixtures: frozenset[str]
    models: frozenset[str]
    reason: str
    url: str

    def applies_to(self, engine: str, version: str) -> bool:
        return self.engine == ANY_ENGINE or (self.engine == engine and version in self.engine_versions)

    def covers(self, fixture_id: str, model: str | None = None, reference: str | None = None) -> bool:
        """True if this case is disputed, for ``model``'s row when one is given."""
        return fixture_id in self.fixtures or (model in self.models and model != reference)


def _strings(entry: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{key} must be a list of non-empty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{key} has duplicates")
    return tuple(value)


def _dispute(entry: Any) -> Dispute:
    if not isinstance(entry, dict):
        raise ValueError("not an object")
    known = {"id", "engine", "engine_versions", "fixtures", "models", "reason", "url"}
    if unknown := sorted(entry.keys() - known):
        raise ValueError(f"unknown field {unknown[0]!r}")
    for key in ("id", "engine", "reason", "url"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if not entry["url"].startswith("https://"):
        raise ValueError("url must be an https link")
    versions, fixtures, models = (_strings(entry, k) for k in ("engine_versions", "fixtures", "models"))
    if bool(fixtures) == bool(models):
        raise ValueError("name either fixtures or models")
    if (entry["engine"] == ANY_ENGINE) == bool(versions):
        raise ValueError('engine_versions is required for a named engine, and not allowed for "*"')
    return Dispute(
        entry["id"], entry["engine"], versions, frozenset(fixtures), frozenset(models), entry["reason"], entry["url"]
    )


def load_disputes(path: Path = DISPUTES_FILE) -> tuple[Dispute, ...]:
    """The committed disputes. Raises ``ValueError`` naming the entry that is not usable."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["disputes"]
        if not isinstance(entries, list):
            raise ValueError("disputes must be a list")
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path.name}: {e}") from e
    out: list[Dispute] = []
    for n, entry in enumerate(entries):
        name = entry.get("id", n) if isinstance(entry, dict) else n
        try:
            out.append(_dispute(entry))
        except ValueError as e:
            raise ValueError(f"{path.name}: dispute {name!r}: {e}") from e
    if len({d.id for d in out}) != len(out):
        raise ValueError(f"{path.name}: two disputes share an id")
    return tuple(out)


def headline(statuses: Collection[Status], disputed: Collection[Status]) -> tuple[Status, bool]:
    """``(status, withheld)`` from the undisputed scored statuses and the disputed ones.

    Leaving out a contested failure must not turn a row into a pass, nor may a contested
    pass carry one. So when the disputed cases would change the status, there is no
    headline: it is withheld, and the status reads ``unsupported`` ("no verdict").
    """
    status = worst_status(statuses) if statuses else Status.UNSUPPORTED
    if disputed and worst_status([*statuses, *disputed]) is not status:
        return Status.UNSUPPORTED, True
    return status, False


def dispute_summary(disputed: Iterable[tuple[Status, Collection[Dispute]]], withheld: bool) -> dict[str, Any] | None:
    """The ``disputed`` object of ``matrix.json``, or None when nothing is disputed.

    ``reasons`` counts can add up to more than ``counts``, because a case can be disputed twice.
    """
    counts = {s.value: 0 for s in SCORED}
    reasons: dict[str, dict[str, Any]] = {}
    for status, disputes in disputed:
        counts[status.value] += 1
        for d in disputes:
            row = reasons.setdefault(d.id, {"id": d.id, "count": 0, "reason": d.reason, "url": d.url})
            row["count"] += 1
    if not reasons:
        return None
    return {
        "counts": counts,
        "headline_withheld": withheld,
        "reasons": sorted(reasons.values(), key=lambda r: (-r["count"], r["id"])),
    }
