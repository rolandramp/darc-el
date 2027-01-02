"""Where Analysis Runs and their Property Findings are kept."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

from vocabulary import AnalysisMethod, Property, Rendition

from .models import AnalysisRun, StoredFinding


@dataclass(frozen=True)
class FindingRef:
    """What tells whether a run would reuse or replace a stored Finding, and which runs that
    concerns."""

    key: str
    doi: str
    property: Property
    text_hash: str | None
    run_ids: frozenset[str]


class AnalysisStore(Protocol):
    def save_run(self, run: AnalysisRun) -> None:
        """Create or update the run (state, outcomes, ...)."""

    def get_finding(self, key: str) -> StoredFinding | None: ...

    def save_finding(self, run_id: str, finding: StoredFinding) -> None:
        """Store (or replace) the Finding with this key and include it in the run."""

    def include_finding(self, run_id: str, key: str) -> None:
        """Include an already stored Finding in the run."""

    def list_runs(self) -> list[AnalysisRun]:
        """All runs, newest first."""

    def get_run(self, run_id: str) -> AnalysisRun | None: ...

    def run_findings(self, run_id: str) -> list[StoredFinding]: ...

    def finding_refs(
        self, dois: Collection[str], method: AnalysisMethod, rendition: Rendition
    ) -> list[FindingRef]:
        """The stored Findings of these Documents by this method and Rendition."""

    def used_seeds(self) -> set[int]:
        """Every `seed` that a stored run or Finding has."""

    def delete_run(self, run_id: str) -> int:
        """Remove the run and the Findings no other run includes; return the Findings removed.

        Findings another run still includes are kept.
        """


class InMemoryAnalysisStore:
    """Keeps everything in memory: for tests, and for CLI runs without a database."""

    def __init__(self) -> None:
        self.runs: dict[str, AnalysisRun] = {}
        self.findings: dict[str, StoredFinding] = {}
        self.included: dict[str, list[str]] = {}

    def save_run(self, run: AnalysisRun) -> None:
        self.runs[run.id] = run.model_copy(deep=True)
        self.included.setdefault(run.id, [])

    def get_finding(self, key: str) -> StoredFinding | None:
        return self.findings.get(key)

    def save_finding(self, run_id: str, finding: StoredFinding) -> None:
        self.findings[finding.key] = finding
        self.include_finding(run_id, finding.key)

    def include_finding(self, run_id: str, key: str) -> None:
        keys = self.included.setdefault(run_id, [])
        if key not in keys:
            keys.append(key)

    def list_runs(self) -> list[AnalysisRun]:
        return sorted(self.runs.values(), key=lambda run: run.started_at, reverse=True)

    def get_run(self, run_id: str) -> AnalysisRun | None:
        return self.runs.get(run_id)

    def run_findings(self, run_id: str) -> list[StoredFinding]:
        return [self.findings[key] for key in self.included.get(run_id, [])]

    def finding_refs(
        self, dois: Collection[str], method: AnalysisMethod, rendition: Rendition
    ) -> list[FindingRef]:
        return [
            FindingRef(
                key=key,
                doi=finding.doi,
                property=finding.property,
                text_hash=finding.text_hash,
                run_ids=frozenset(run_id for run_id, keys in self.included.items() if key in keys),
            )
            for key, finding in self.findings.items()
            if finding.doi in dois and finding.method is method and finding.rendition is rendition
        ]

    def used_seeds(self) -> set[int]:
        records = [*self.runs.values(), *self.findings.values()]
        return {record.seed for record in records if record.seed is not None}

    def delete_run(self, run_id: str) -> int:
        self.runs.pop(run_id, None)
        keys = self.included.pop(run_id, [])
        still_included = {key for others in self.included.values() for key in others}
        orphans = [key for key in keys if key not in still_included]
        for key in orphans:
            self.findings.pop(key, None)
        return len(orphans)
