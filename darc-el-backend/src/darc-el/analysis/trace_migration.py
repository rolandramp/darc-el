"""The one-off migration of Analysis Runs stored before Langfuse links: it records whether each
run was traced, and gives the Findings each run analysed the id of the Trace that produced them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from infra import tracing
from infra.tracing import TraceRef

from .models import AnalysisRun
from .store import AnalysisStore

logger = logging.getLogger(__name__)


class TraceLookup(Protocol):
    """The Traces Langfuse holds; the `infra.tracing` module is the real one."""

    def check_reachable(self) -> None:
        """Raise TracingUnavailable unless Langfuse answers and accepts the keys."""

    def session_traces(self, session_id: str) -> list[TraceRef]: ...


@dataclass(frozen=True)
class MigrationSummary:
    checked: int
    traced: int
    untraced: int
    findings_linked: int


def migrate_traces(
    store: AnalysisStore, lookup: TraceLookup = tracing, recheck: bool = False
) -> MigrationSummary:
    """Check every run whose `traced` is unknown (and, with `recheck`, every run marked
    untraced) against its Langfuse Session. A run with no Trace there is untraced. Otherwise it
    is traced, and each Finding it analysed gets the Trace of its Document, unless the Finding
    has a Trace id already. Running it again changes nothing.

    Langfuse is asked about every run before anything is written: when it can't be asked
    (TracingUnavailable, or any other error), the store is left unchanged."""
    lookup.check_reachable()
    # Newest first: a Finding analysed again by a later run (overwrite) holds that run's
    # answer, so that run's Trace is set first and an older run's never replaces it.
    runs = [
        run for run in store.list_runs() if run.traced is None or (recheck and run.traced is False)
    ]
    sessions = [(run, lookup.session_traces(run.id)) for run in runs]

    traced = untraced = linked = 0
    for run, traces in sessions:
        if not traces:
            untraced += 1
            if run.traced is None:
                store.save_run(run.model_copy(update={"traced": False}))
            continue
        traced += 1
        by_doi = _latest_by_doi(run, traces)
        for outcome in run.outcomes:
            trace_id = by_doi.get(outcome.doi)
            if outcome.status == "analysed" and outcome.key and trace_id:
                linked += store.set_finding_trace_id(outcome.key, trace_id)
        store.save_run(run.model_copy(update={"traced": True}))
    return MigrationSummary(len(runs), traced, untraced, linked)


def _latest_by_doi(run: AnalysisRun, traces: list[TraceRef]) -> dict[str, str]:
    """Each Document's Trace in the run's Session: the latest when there are several."""
    by_doi: dict[str, list[TraceRef]] = {}
    for ref in traces:
        if ref.doi:
            by_doi.setdefault(ref.doi, []).append(ref)
    latest: dict[str, str] = {}
    for doi, refs in by_doi.items():
        newest, *older = sorted(refs, key=lambda ref: ref.timestamp, reverse=True)
        latest[doi] = newest.id
        if older:
            logger.warning(
                "Run %s has %d Traces for %s: using the latest, %s; ignoring %s",
                run.id,
                len(refs),
                doi,
                newest.id,
                ", ".join(ref.id for ref in older),
            )
    return latest
