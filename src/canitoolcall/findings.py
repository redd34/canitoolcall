"""Finding pages (``findings.json``): confirmed parser bugs, described by their symptom.

The file holds what a person wrote: symptom, cause, workaround, upstream threads and the
fixtures that show the bug. Where a finding fails and passes is never written down. The site
works it out from the results each time it is built.

``causes`` names the engines where we confirmed this cause, and the version we checked it on.
Another engine that fails a listed fixture is shown apart, because it may fail for another reason.

Each finding has the permanent page ``findings/<id>.html``. Never rename or remove an id:
people link to it. A finding that no engine shows any more keeps its page, which then says so.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

FINDINGS_FILE = Path(__file__).resolve().parent / "findings.json"


@dataclass(frozen=True)
class Finding:
    id: str
    title: str
    symptom: str
    fixtures: Sequence[str]
    causes: Mapping[str, Mapping[str, str]]
    """Engine name -> ``checked`` (engine version) and ``text``."""
    upstream: Sequence[str]
    """Issue and pull request URLs. Their states are in ``docs/upstream-reports.md``."""
    workaround: Mapping[str, str] | None = None
    """``text`` and the ``url`` of its source."""
    note: str | None = None

    @property
    def page(self) -> str:
        """Site-relative path of the finding's page."""
        return f"findings/{self.id}.html"


def load_findings(path: Path = FINDINGS_FILE) -> tuple[Finding, ...]:
    """The committed findings, in file order."""
    return tuple(Finding(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))["findings"])


def matching(findings: Iterable[Finding], engine: str, failing: Collection[str]) -> list[str]:
    """Ids of the findings with a confirmed cause on ``engine`` that one of the ``failing`` fixtures shows."""
    return [f.id for f in findings if engine in f.causes and not set(failing).isdisjoint(f.fixtures)]
