"""Analysis Runs: one Analysis Method over a set of Documents and Properties.

A run reuses a stored Finding with the same inputs (finding_key) unless told to ask again, so an
interrupted or repeated run only asks the model for what's missing, and a changed Prompt Set only
recomputes its own Property. Asking again either overwrites those Findings or, with a `seed` none
of them has, keeps them.
"""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass

from corpus import RenditionStore
from ground_truth import GroundTruth
from infra import tracing
from infra.clock import utc_now
from infra.doi import normalize_doi
from vocabulary import AnalysisMethod, Property, Rendition

from .asker import AskError, PropertyAsker
from .methods import NO_CHANGES, MethodBuilder, TextChanges
from .models import (
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    PromptNumbers,
    RunScope,
    StoredFinding,
    StoredFindingsChoice,
    finding_key,
    parameters_recorded,
)
from .prompt_links import PromptLinks
from .prompt_sets import PromptSet, PromptSetRepository, PromptSetVersion
from .prompted import PromptedMethod
from .retrieval import RetrievalMethod, RetrievalSettings, passage
from .store import AnalysisStore, FindingRef

# Problems with one Document x Property; the run goes on. Anything else (model or
# database unreachable) fails the run.
FINDING_ERRORS = (AskError, FileNotFoundError, ValueError)


# The seeds to pick from when a run asks again: from 1, since Strata reads 0 as "the engine's own
# default".
SEEDS = range(1, 1_000_000)


class RunCancelled(Exception):
    pass


def seed_in_use(seed: int | None) -> ValueError:
    return ValueError(
        f"seed {seed} is already used by stored Findings that this run would reuse: enter another "
        "seed, or none to get an unused one"
    )


def run_finding_key(run: AnalysisRun, doi: str, prop: Property, text_hash: str | None) -> str:
    """The key of the run's Finding for one Document x Property, from a text with this hash."""
    if not parameters_recorded(run.max_tokens):
        raise RuntimeError("the run has no recorded Model Parameters")
    return finding_key(
        doi,
        prop,
        run.method,
        run.rendition,
        run.model,
        run.prompt_versions[prop],
        run.settings,
        **run.recorded_parameters(),
        text_hash=text_hash,
    )


@dataclass(frozen=True)
class TracedConfiguration:
    """What a Document x Property is asked with, as its Trace shows it. `parameters` are the
    model's effective Model Parameters (None: not sent; for `use_json_schema`, not recorded);
    `prompt_version` is the Prompt Set Version's tag; `retrieval` is None for the Prompted
    Method."""

    method: AnalysisMethod
    rendition: Rendition
    model: str
    parameters: dict[str, object]
    prompt_version: str
    prompt_number: int
    retrieval: RetrievalSettings | None


def property_trace(
    name: str,
    doi: str,
    prop: Property,
    configuration: TracedConfiguration,
    *,
    prompt: tracing.PromptLink | None,
    run_id: str | None = None,
    extra_tags: Sequence[str] = (),
) -> AbstractContextManager[tracing.OpenObservation]:
    """The Trace of one Document x Property, in the Session of the Analysis Run `run_id` if given,
    with its calls linked to the Langfuse prompt `prompt`.

    Langfuse's charts group by the whole list of tags, so one list is one configuration: keep the
    order fixed, and nothing in it that changes per Document."""
    method, model = configuration.method.value, configuration.model
    retrieval = configuration.retrieval
    return tracing.trace_scope(
        name,
        input={"doi": doi, "property": prop.value},
        version=f"v{configuration.prompt_number}",
        session_id=run_id,
        metadata={
            **({} if run_id is None else {"run_id": run_id}),
            "doi": doi,
            "method": method,
            "rendition": configuration.rendition.value,
            "model": model,
            **configuration.parameters,
            "prompt_version": configuration.prompt_version,
            **(retrieval.metadata() if retrieval else {}),
        },
        tags=[*extra_tags, method, model, prop.value, *(retrieval.tags() if retrieval else [])],
        prompt=prompt,
    )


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
        self, request: AnalysisRunRequest, *, check_seed: bool = True
    ) -> tuple[AnalysisRun, dict[Property, PromptSet], PropertyAsker]:
        """Resolve Documents, Prompt Set versions and model; raises ValueError if nothing to do.

        Each Property uses the version chosen in `prompt_numbers`, or else the one that is the
        latest now; a save while the run executes does not change it. PromptSetNotFound for a
        Property without a Prompt Set or without the chosen version.

        With `ask_again` the run gets a new seed; ValueError when the request gives one that a
        Finding the run would reuse has, unless the caller checks that (`check_seed` False)."""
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
        overrides = request.nullable_overrides()
        if request.ask_again and request.seed is None:
            overrides["seed"] = self.new_seed()
        asker = self.asker_factory(request.model).with_overrides(
            max_tokens=request.max_tokens, **overrides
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
            **asker.recorded_parameters(),
            properties=properties,
            prompt_versions={prop: version.tag for prop, version in versions.items()},
            prompt_numbers={prop: version.number for prop, version in versions.items()},
            dois=dois,
            scope=scope,
            started_at=utc_now(),
            message="Run planned.",
            traced=tracing.calls_are_traced(),
        )
        if check_seed and request.ask_again and self.matching_findings(run):
            raise seed_in_use(run.seed)
        return run, prompt_sets, asker

    def new_seed(self) -> int:
        """A seed that no stored run or Finding has. Picked at random, so that a run planned at
        the same time, or one that is not stored, gets another one."""
        used = self.store.used_seeds()
        unused = [seed for seed in SEEDS if seed not in used]
        if not unused:
            raise ValueError("no unused seed is left: enter one")
        return random.choice(unused)

    def matching_findings(
        self, run: AnalysisRun, changes: TextChanges = NO_CHANGES
    ) -> list[FindingRef]:
        """The stored Findings with the inputs of this planned run: those it would reuse, or
        replace when it overwrites, once these changes are made. For a Document whose Rendition
        is extracted they include those from any earlier text: the new one may equal it."""
        return [
            ref
            for ref in self.store.finding_refs(run.dois, run.method, run.rendition)
            if ref.property in run.properties
            and ref.key == run_finding_key(run, ref.doi, ref.property, ref.text_hash)
            and self._may_use_text(run, ref, changes)
        ]

    def _may_use_text(self, run: AnalysisRun, ref: FindingRef, changes: TextChanges) -> bool:
        """Whether the run would, or may, ask about the text this Finding came from."""
        try:
            text = self.methods.known_text(
                run.method, ref.doi, run.rendition, run.chunk_version, changes
            )
        except FINDING_ERRORS:  # no text: the run's own Finding fails
            return False
        return text is None or text.text_hash == ref.text_hash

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
        stored_findings: StoredFindingsChoice = StoredFindingsChoice.REUSE,
        on_progress: Callable[[AnalysisRun, FindingOutcome], None] | None = None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> AnalysisRun:
        """Analyse every Document x Property; the run's state and outcomes are saved as it goes.
        With KEEP, one that is stored with the same inputs fails instead of being replaced."""
        links = PromptLinks(self.prompt_sets, run.prompt_numbers)
        run.state, run.message = "running", "Run in progress."
        self.store.save_run(run)
        try:
            method = self.methods.build(run.method, asker, run.chunk_version, run.keyword_search)
            for doi in run.dois:
                for prop in run.properties:
                    if should_stop():
                        raise RunCancelled
                    outcome = self._one(run, method, doi, prompt_sets[prop], links, stored_findings)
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
        run.finished_at = utc_now()
        self.store.save_run(run)
        return run

    def _one(
        self,
        run: AnalysisRun,
        method: PromptedMethod | RetrievalMethod,
        doi: str,
        prompt_set: PromptSet,
        links: PromptLinks,
        stored_findings: StoredFindingsChoice,
    ) -> FindingOutcome:
        """One Document x Property. Asking the model is one Trace, whose id the new Finding
        records; a reused Finding opens none and keeps the one that produced it. The key holds the
        hash of the text the method uses, so a changed text is asked about again."""
        prop = prompt_set.property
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
        key = run_finding_key(run, doi, prop, text.text_hash)
        replace = stored_findings is StoredFindingsChoice.REPLACE
        stored = None if replace else self.store.get_finding(key)
        if stored is not None and stored_findings is StoredFindingsChoice.KEEP:
            return failed(seed_in_use(run.seed), text.figure_values)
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

        prompt, waited_s = links.get(prop)
        started += waited_s
        try:
            # Opened in the operation's worker thread, which makes the calls. The errors are
            # caught outside it: one that leaves the block marks the Trace as an error.
            with property_trace(
                "analysis",
                doi,
                prop,
                TracedConfiguration(
                    method=run.method,
                    rendition=run.rendition,
                    model=run.model,
                    parameters=run.recorded_parameters(),
                    prompt_version=run.prompt_versions[prop],
                    prompt_number=run.prompt_numbers[prop],
                    retrieval=method.retrieval,
                ),
                prompt=prompt,
                run_id=run.id,
            ) as trace:
                result = method.find(doi, run.rendition, prompt_set)
                trace.set_output(result.finding.model_dump(mode="json"))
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
            **run.recorded_parameters(),
            text_hash=text.text_hash,
            shown_text=passage(result.retrieved) if result.retrieved else None,
            pages_asked=result.calls,
            pages_failed=result.failed_calls,
            duration_s=duration,
            created_at=utc_now(),
            trace_id=trace.id,
            own_trace=trace.id is not None,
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
        return self.execute(
            run,
            prompt_sets,
            asker,
            stored_findings=request.stored_findings,
            **kwargs,
        )
