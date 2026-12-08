"""Analysis Runs: one Analysis Method over a set of Documents and Properties.

A run reuses a stored Finding with the same inputs (finding_key) unless asked to
overwrite, so an interrupted or repeated run only asks the model for what's missing,
and a changed Prompt Set only recomputes its own Property.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from core.doi import normalize_doi
from core.property_analysis import (
    AnalysisMethod,
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    StoredFinding,
    finding_key,
)
from service.analysis_store import AnalysisStore
from service.ground_truth_service import GroundTruth
from service.prompt_set_service import PromptSet, load_prompt_sets
from service.prompted_method import PromptedMethod
from service.property_asker import AskError, PropertyAsker
from service.rendition_store import RenditionDocument, RenditionStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunCancelled(Exception):
    pass


class AnalysisRunService:
    def __init__(
        self,
        renditions: RenditionStore,
        prompts_dir: Path,
        asker_factory: Callable[[str | None], PropertyAsker],
        store: AnalysisStore,
        ground_truth: GroundTruth | None = None,
    ) -> None:
        self.renditions = renditions
        self.prompts_dir = prompts_dir
        self.asker_factory = asker_factory
        self.store = store
        self.ground_truth = ground_truth

    # -- planning ---------------------------------------------------------

    def plan(self, request: AnalysisRunRequest) -> tuple[AnalysisRun, dict, PropertyAsker]:
        """Resolve Documents, Prompt Set versions and model; raises ValueError if nothing to do."""
        if request.method is not AnalysisMethod.PROMPTED:
            raise ValueError(f"the {request.method.value} method is not available yet")
        properties = list(dict.fromkeys(request.properties))
        prompt_sets = load_prompt_sets(self.prompts_dir, properties)
        dois = self._documents(request)
        if not dois:
            raise ValueError(
                f"no Documents to analyse: none has a {request.rendition.value} Rendition"
            )
        asker = self.asker_factory(request.model)
        run = AnalysisRun(
            id=uuid.uuid4().hex[:12],
            method=request.method,
            rendition=request.rendition,
            model=asker.model,
            properties=properties,
            prompt_versions={prop: prompt_sets[prop].version_tag() for prop in properties},
            dois=dois,
            started_at=_now_iso(),
            message="Run planned.",
        )
        return run, prompt_sets, asker

    def _documents(self, request: AnalysisRunRequest) -> list[str]:
        if request.dois:
            return list(dict.fromkeys(normalize_doi(doi) for doi in request.dois))
        available = self.renditions.available(request.rendition)
        if self.ground_truth is None:
            return sorted(available)
        return [doi for doi in self.ground_truth.dois() if doi in available]

    # -- execution --------------------------------------------------------

    def execute(
        self,
        run: AnalysisRun,
        prompt_sets: dict,
        asker: PropertyAsker,
        overwrite: bool = False,
        on_progress: Callable[[AnalysisRun, FindingOutcome], None] | None = None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> AnalysisRun:
        """Analyse every Document x Property; the run's state and outcomes are saved as it goes."""
        method = PromptedMethod(asker)
        run.state, run.message = "running", "Run in progress."
        self.store.save_run(run)
        try:
            for doi in run.dois:
                document: RenditionDocument | None = None
                document_error: str | None = None
                for prop in run.properties:
                    if should_stop():
                        raise RunCancelled
                    prompt_set: PromptSet = prompt_sets[prop]
                    key = finding_key(
                        doi, prop, run.method, run.rendition, run.model, run.prompt_versions[prop]
                    )
                    stored = None if overwrite else self.store.get_finding(key)
                    if stored is not None:
                        self.store.include_finding(run.id, key)
                        outcome = FindingOutcome(
                            doi=doi,
                            property=prop,
                            status="reused",
                            key=key,
                            reported=stored.reported,
                            verified=stored.verified,
                        )
                    else:
                        if document is None and document_error is None:
                            try:
                                document = self.renditions.read(doi, run.rendition)
                            except FileNotFoundError as exc:
                                document_error = str(exc)
                        if document is None:
                            outcome = FindingOutcome(
                                doi=doi, property=prop, status="failed", error=document_error
                            )
                        else:
                            outcome = self._analyse(run, method, document, prompt_set, key)
                    run.outcomes.append(outcome)
                    self.store.save_run(run)
                    if on_progress:
                        on_progress(run, outcome)
        except RunCancelled:
            run.state, run.message = "cancelled", "Run cancelled."
        except Exception as exc:
            run.state, run.message = "failed", f"Run failed: {exc}"
        else:
            summary = run.summary()
            run.state = "completed"
            run.message = (
                f"{summary['analysed']} analysed, {summary['reused']} reused, "
                f"{summary['failed']} failed."
            )
        run.finished_at = _now_iso()
        self.store.save_run(run)
        return run

    def _analyse(
        self,
        run: AnalysisRun,
        method: PromptedMethod,
        document: RenditionDocument,
        prompt_set: PromptSet,
        key: str,
    ) -> FindingOutcome:
        prop = prompt_set.property
        started = time.monotonic()
        try:
            finding, pages = method.find(document, prompt_set)
        except AskError as exc:
            return FindingOutcome(
                doi=document.doi,
                property=prop,
                status="failed",
                error=str(exc),
                duration_s=round(time.monotonic() - started, 2),
            )
        duration = round(time.monotonic() - started, 2)
        stored = StoredFinding(
            **finding.model_dump(exclude={"verified"}),
            key=key,
            file_name=Path(document.path).stem + ".pdf",
            method=run.method,
            rendition=run.rendition,
            model=run.model,
            prompt_version=run.prompt_versions[prop],
            pages_asked=len(pages),
            pages_failed=sum(1 for page in pages if page.error),
            duration_s=duration,
            created_at=_now_iso(),
        )
        self.store.save_finding(run.id, stored)
        return FindingOutcome(
            doi=document.doi,
            property=prop,
            status="analysed",
            key=key,
            reported=stored.reported,
            verified=stored.verified,
            duration_s=duration,
        )

    def run(self, request: AnalysisRunRequest, **kwargs) -> AnalysisRun:
        run, prompt_sets, asker = self.plan(request)
        return self.execute(run, prompt_sets, asker, overwrite=request.overwrite, **kwargs)
