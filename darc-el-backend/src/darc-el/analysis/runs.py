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

from corpus import RenditionStore
from ground_truth import GroundTruth
from infra import tracing
from infra.doi import normalize_doi
from infra.llm import ReasoningEffort
from vocabulary import AnalysisMethod, Property, Rendition

from .asker import AskError, PropertyAsker
from .methods import MethodBuilder
from .models import (
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    PromptNumbers,
    RunScope,
    StoredFinding,
    finding_key,
    parameters_recorded,
)
from .prompt_sets import PromptSet, PromptSetRepository, PromptSetVersion
from .prompted import PromptedMethod
from .retrieval import RetrievalMethod
from .store import AnalysisStore

# Problems with one Document x Property; the run goes on. Anything else (model or
# database unreachable) fails the run.
FINDING_ERRORS = (AskError, FileNotFoundError, ValueError)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunCancelled(Exception):
    pass


# An Analysis Run's Trace of one Document: its name, and the metadata key holding the DOI.
TRACE_NAME = "analysis"
TRACE_DOI_KEY = "doi"


def trace_metadata(
    doi: str,
    method: AnalysisMethod,
    rendition: Rendition,
    model: str,
    *,
    temperature: float | None,
    max_tokens: int | None,
    use_json_schema: bool | None,
    top_p: float | None,
    reasoning_effort: ReasoningEffort | None,
    seed: int | None,
    presence_penalty: float | None,
    top_k: int | None,
    prompt_versions: dict[Property, str],
) -> dict[str, object]:
    """What a Trace of one Document's chat calls records: the Document, the Analysis Method,
    the model and its effective Model Parameters (None: not sent; for `use_json_schema`, not
    recorded), and the Prompt Set versions."""
    return {
        TRACE_DOI_KEY: doi,
        "method": method.value,
        "rendition": rendition.value,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "use_json_schema": use_json_schema,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "seed": seed,
        "presence_penalty": presence_penalty,
        "top_k": top_k,
        "prompt_versions": {prop.value: version for prop, version in prompt_versions.items()},
    }


class AnalysisRunService:
    def __init__(
        self,
        renditions: RenditionStore,
        prompt_sets: PromptSetRepository,
        asker_factory: Callable[[str | None], PropertyAsker],
        store: AnalysisStore,
        ground_truth: GroundTruth | None = None,
        methods: MethodBuilder | None = None,
    ) -> None:
        self.renditions = renditions
        self.prompt_sets = prompt_sets
        self.asker_factory = asker_factory
        self.store = store
        self.ground_truth = ground_truth
        self.methods = methods or MethodBuilder(renditions)

    # -- planning ---------------------------------------------------------

    def check(self, method: AnalysisMethod, chunking: str | None = None) -> None:
        """NotConfigured when this Analysis Method is not set up, ValueError when it needs a
        Chunk version and `chunking` names an unknown one."""
        self.methods.check(method, chunking)

    def documents_with(self, rendition: Rendition) -> set[str]:
        """The DOIs of the Documents that have a Markdown Rendition of this kind."""
        return set(self.renditions.available(rendition))

    def chosen_versions(
        self, properties: list[Property], numbers: PromptNumbers
    ) -> dict[Property, PromptSetVersion]:
        """The Prompt Set Versions chosen by number. ValueError for a Property that is not among
        `properties`, PromptSetNotFound for a number that does not exist."""
        outside = [prop.value for prop in numbers if prop not in properties]
        if outside:
            raise ValueError(
                f"prompt_numbers names {', '.join(outside)}, but the request covers only "
                f"{', '.join(prop.value for prop in properties)}"
            )
        return {prop: self.prompt_sets.get(prop, number) for prop, number in numbers.items()}

    def plan(
        self, request: AnalysisRunRequest
    ) -> tuple[AnalysisRun, dict[Property, PromptSet], PropertyAsker]:
        """Resolve Documents, Prompt Set versions and model; raises ValueError if nothing to do.

        Each Property uses the version chosen in `prompt_numbers`, or else the one that is the
        latest now; a save while the run executes does not change it. PromptSetNotFound for a
        Property without a Prompt Set or without the chosen version."""
        chunk_version = self.methods.version(request.method, request.chunking)
        properties = list(dict.fromkeys(request.properties))
        chosen = self.chosen_versions(properties, request.prompt_numbers)
        versions = {prop: chosen.get(prop) or self.prompt_sets.latest(prop) for prop in properties}
        prompt_sets = {prop: version.prompt_set for prop, version in versions.items()}
        scope = self._scope(request)
        dois = self._documents(request, scope)
        if not dois:
            raise ValueError(
                f"no Documents to analyse: none has a {request.rendition.value} Rendition"
            )
        # The effective Model Parameters: the override if given, else the registry value. A
        # nullable parameter given as None is an override to "not sent".
        asker = self.asker_factory(request.model).with_overrides(
            max_tokens=request.max_tokens, **request.nullable_overrides()
        )
        run = AnalysisRun(
            id=uuid.uuid4().hex[:12],
            method=request.method,
            rendition=request.rendition,
            model=asker.model,
            settings=self.methods.settings(
                request.method, request.chunking, request.keyword_search
            ),
            chunk_version=chunk_version.name if chunk_version else None,
            keyword_search=self.methods.keyword_search(request.method, request.keyword_search),
            temperature=asker.temperature,
            max_tokens=asker.max_tokens,
            top_p=asker.top_p,
            reasoning_effort=asker.reasoning_effort,
            seed=asker.seed,
            presence_penalty=asker.presence_penalty,
            top_k=asker.top_k,
            use_json_schema=asker.use_json_schema,
            properties=properties,
            prompt_versions={prop: version.tag for prop, version in versions.items()},
            prompt_numbers={prop: version.number for prop, version in versions.items()},
            dois=dois,
            scope=scope,
            started_at=_now_iso(),
            message="Run planned.",
            traced=tracing.calls_are_traced(),
        )
        return run, prompt_sets, asker

    def _scope(self, request: AnalysisRunRequest) -> RunScope:
        if request.scope is not None:
            return request.scope
        if request.dois:
            return "custom"
        return "corpus" if self.ground_truth is None else "ground_truth"

    def _documents(self, request: AnalysisRunRequest, scope: RunScope) -> list[str]:
        """The DOIs given, or every Document of the scope that has the Rendition."""
        if request.dois:
            return list(dict.fromkeys(normalize_doi(doi) for doi in request.dois))
        available = self.documents_with(request.rendition)
        if scope == "ground_truth" and self.ground_truth is not None:
            return [doi for doi in self.ground_truth.dois() if doi in available]
        return sorted(available)

    # -- execution --------------------------------------------------------

    def execute(
        self,
        run: AnalysisRun,
        prompt_sets: dict[Property, PromptSet],
        asker: PropertyAsker,
        overwrite: bool = False,
        on_progress: Callable[[AnalysisRun, FindingOutcome], None] | None = None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> AnalysisRun:
        """Analyse every Document x Property; the run's state and outcomes are saved as it goes."""
        run.state, run.message = "running", "Run in progress."
        self.store.save_run(run)
        try:
            method = self.methods.build(run.method, asker, run.chunk_version, run.keyword_search)
            for doi in run.dois:
                # One Trace per Document, in the run's Session. This runs in the operation's
                # worker thread, so the Trace holds every call the method makes for it.
                with tracing.trace_scope(
                    TRACE_NAME,
                    session_id=run.id,
                    metadata=self._trace_metadata(run, doi),
                    tags=[run.method.value, run.model],
                ) as trace_id:
                    for prop in run.properties:
                        if should_stop():
                            raise RunCancelled
                        outcome = self._one(
                            run, method, doi, prompt_sets[prop], overwrite, trace_id
                        )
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

    @staticmethod
    def _trace_metadata(run: AnalysisRun, doi: str) -> dict[str, object]:
        """The run's identity and the Model Parameters recorded on it, for a Document's Trace."""
        return {
            "run_id": run.id,
            **trace_metadata(
                doi,
                run.method,
                run.rendition,
                run.model,
                temperature=run.temperature,
                max_tokens=run.max_tokens,
                use_json_schema=run.use_json_schema,
                top_p=run.top_p,
                reasoning_effort=run.reasoning_effort,
                seed=run.seed,
                presence_penalty=run.presence_penalty,
                top_k=run.top_k,
                prompt_versions=run.prompt_versions,
            ),
        }

    def _one(
        self,
        run: AnalysisRun,
        method: PromptedMethod | RetrievalMethod,
        doi: str,
        prompt_set: PromptSet,
        overwrite: bool,
        trace_id: str | None = None,
    ) -> FindingOutcome:
        """One Document x Property. A Finding it creates records `trace_id`, the Trace it was
        made in; a reused one keeps the Trace that produced it. The key holds the hash of the text
        the method uses, so a changed text is asked about again."""
        prop = prompt_set.property
        max_tokens = run.max_tokens
        if not parameters_recorded(max_tokens):
            raise RuntimeError("the run has no recorded Model Parameters")
        started = time.monotonic()

        def failed(error: Exception, figure_values: bool = False) -> FindingOutcome:
            return FindingOutcome(
                doi=doi,
                property=prop,
                status="failed",
                error=str(error),
                duration_s=round(time.monotonic() - started, 2),
                figure_values=figure_values,
            )

        try:
            text = method.source_text(doi, run.rendition)
        except FINDING_ERRORS as exc:
            return failed(exc)
        key = finding_key(
            doi,
            prop,
            run.method,
            run.rendition,
            run.model,
            run.prompt_versions[prop],
            run.settings,
            temperature=run.temperature,
            max_tokens=max_tokens,
            top_p=run.top_p,
            reasoning_effort=run.reasoning_effort,
            seed=run.seed,
            presence_penalty=run.presence_penalty,
            top_k=run.top_k,
            use_json_schema=run.use_json_schema,
            text_hash=text.text_hash,
        )
        stored = None if overwrite else self.store.get_finding(key)
        if stored is not None:
            self.store.include_finding(run.id, key)
            return FindingOutcome(
                doi=doi,
                property=prop,
                status="reused",
                key=key,
                reported=stored.reported,
                verified=stored.verified,
                figure_values=text.figure_values,
            )

        try:
            result = method.find(doi, run.rendition, prompt_set)
        except FINDING_ERRORS as exc:
            return failed(exc, text.figure_values)
        duration = round(time.monotonic() - started, 2)
        stored = StoredFinding(
            **result.finding.model_dump(exclude={"verified"}),
            key=key,
            file_name=result.file_name,
            method=run.method,
            rendition=run.rendition,
            model=run.model,
            prompt_version=run.prompt_versions[prop],
            settings=run.settings,
            temperature=run.temperature,
            max_tokens=run.max_tokens,
            top_p=run.top_p,
            reasoning_effort=run.reasoning_effort,
            seed=run.seed,
            presence_penalty=run.presence_penalty,
            top_k=run.top_k,
            use_json_schema=run.use_json_schema,
            text_hash=text.text_hash,
            pages_asked=result.calls,
            pages_failed=result.failed_calls,
            duration_s=duration,
            created_at=_now_iso(),
            trace_id=trace_id,
        )
        self.store.save_finding(run.id, stored)
        return FindingOutcome(
            doi=doi,
            property=prop,
            status="analysed",
            key=key,
            reported=stored.reported,
            verified=stored.verified,
            duration_s=duration,
            figure_values=text.figure_values,
        )

    def run(self, request: AnalysisRunRequest, **kwargs) -> AnalysisRun:
        run, prompt_sets, asker = self.plan(request)
        return self.execute(run, prompt_sets, asker, overwrite=request.overwrite, **kwargs)
