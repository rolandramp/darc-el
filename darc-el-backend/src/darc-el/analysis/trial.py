"""Prompt Trial: run one Prompt Set on one Document and compare with the Ground Truth.

Nothing is stored; this is the loop for tailoring Prompt Sets.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from corpus import RenditionStore
from ground_truth import ExpectedFinding, GroundTruth
from indexing import CHUNKING_FIELD, RetrievedChunk
from infra import tracing
from infra.doi import normalize_doi
from pydantic import BaseModel, Field, computed_field
from vocabulary import AnalysisMethod, Property, Rendition

from .asker import PropertyAsker
from .methods import MethodBuilder
from .models import Evidence, PropertyFinding
from .prompt_links import PromptLinks
from .prompt_sets import PromptSetRepository
from .prompted import PageOutcome
from .retrieval_options import KEYWORD_SEARCH_FIELD
from .runs import TracedConfiguration, property_trace


class PromptTrialRequest(BaseModel):
    doi: str
    property: Property
    rendition: Rendition = Rendition.OCR
    method: AnalysisMethod = AnalysisMethod.PROMPTED
    model: str | None = Field(default=None, description="Chat model; empty = the default model.")
    version: int | None = Field(
        default=None, ge=1, description="Prompt Set version number; empty = the latest version."
    )
    chunking: str | None = Field(
        default=None, description=f"{CHUNKING_FIELD} The Prompted Method ignores it."
    )
    keyword_search: bool = Field(default=False, description=KEYWORD_SEARCH_FIELD)


class PromptTrialResult(BaseModel):
    doi: str
    property: Property
    method: AnalysisMethod
    rendition: Rendition
    model: str
    prompt_version: str = Field(description="Tag of the Prompt Set version used, e.g. v3+1a2b….")
    chunk_version: str | None = Field(
        default=None, description="Retrieval Method: name of the Chunk version searched."
    )
    keyword_search: bool = Field(
        default=False,
        description="Retrieval Method: whether the Chunks were also ranked by keyword.",
    )
    finding: PropertyFinding
    expected: ExpectedFinding | None = Field(
        default=None, description="None when the Document is not in the Ground Truth."
    )
    used_as_example: bool = Field(
        description="The Document is a few-shot example source and is excluded from scoring."
    )
    pages: list[PageOutcome] = Field(
        default_factory=list, description="Prompted Method: the answer for every page."
    )
    retrieved: list[RetrievedChunk] = Field(
        default_factory=list, description="Retrieval Method: the Chunks the model was shown."
    )
    back_matter_from: int | None = None
    duration_s: float
    trace_id: str | None = Field(
        default=None, description="The Langfuse Trace of this trial; None when untraced."
    )

    @computed_field
    @property
    def langfuse_trace_url(self) -> str | None:
        """The page of that Trace: None unless the trial was traced and the links are configured."""
        return tracing.trace_url(self.trace_id)


class PromptTrialService:
    def __init__(
        self,
        store: RenditionStore,
        prompt_sets: PromptSetRepository,
        asker_factory: Callable[[str | None], PropertyAsker],
        ground_truth: GroundTruth | None = None,
        methods: MethodBuilder | None = None,
    ) -> None:
        self.store = store
        self.prompt_sets = prompt_sets
        self.asker_factory = asker_factory
        self.ground_truth = ground_truth
        self.methods = methods or MethodBuilder(store)

    def run(
        self,
        request: PromptTrialRequest,
        on_page: Callable[[PageOutcome], None] | None = None,
    ) -> PromptTrialResult:
        chunk_version = self.methods.version(request.method, request.chunking)
        doi = normalize_doi(request.doi)
        if request.version is None:
            version = self.prompt_sets.latest(request.property)
        else:
            version = self.prompt_sets.get(request.property, request.version)
        prompt_set = version.prompt_set
        if doi not in self.store.available(request.rendition):
            raise FileNotFoundError(f"no {request.rendition.value} Rendition for {doi}")
        asker = self.asker_factory(request.model)
        method = self.methods.build(request.method, asker, request.chunking, request.keyword_search)

        started = time.monotonic()
        method.source_text(doi, request.rendition)  # fails without text, before a Trace opens
        links = PromptLinks(self.prompt_sets, {request.property: version.number})
        prompt, waited_s = links.get(request.property)
        started += waited_s
        with property_trace(
            "prompt-trial",
            doi,
            request.property,
            TracedConfiguration(
                method=request.method,
                rendition=request.rendition,
                model=asker.model,
                parameters=asker.recorded_parameters(),
                prompt_version=version.tag,
                prompt_number=version.number,
                retrieval=method.retrieval,
            ),
            prompt=prompt,
            extra_tags=["prompt-trial"],
        ) as trace:
            result = method.find(doi, request.rendition, prompt_set, on_page=on_page)
            trace.set_output(result.finding.model_dump(mode="json"))
        return PromptTrialResult(
            doi=doi,
            property=request.property,
            method=request.method,
            rendition=request.rendition,
            model=asker.model,
            prompt_version=version.tag,
            chunk_version=chunk_version.name if chunk_version else None,
            keyword_search=self.methods.keyword_search(request.method, request.keyword_search),
            finding=result.finding,
            expected=self._expected(doi, request.property),
            used_as_example=doi in prompt_set.excluded_dois(),
            pages=result.pages,
            retrieved=result.retrieved,
            back_matter_from=result.back_matter_from,
            duration_s=round(time.monotonic() - started, 2),
            trace_id=trace.id,
        )

    def _expected(self, doi: str, prop: Property) -> ExpectedFinding | None:
        if self.ground_truth is None or doi not in self.ground_truth:
            return None
        return self.ground_truth.expected(doi, prop)


def _number(value: float | None) -> str:
    return "?" if value is None else f"{value:g}"


def _from_figure(evidence: Evidence) -> str:
    return " (from a figure)" if evidence.from_figure else ""


def format_trial(result: PromptTrialResult) -> str:
    """Plain-text report of a trial, for the CLI."""
    finding = result.finding
    lines = [
        f"{result.doi} · {result.property.value} · {result.method.value}/{result.rendition.value}"
        f" · {result.model} · prompt {result.prompt_version} · {result.duration_s}s",
    ]
    if result.used_as_example:
        lines.append("! this Document is a few-shot example source: excluded from the Benchmark")
    errors = [p for p in result.pages if p.error]
    if result.retrieved:
        how = f"{result.chunk_version}{', keyword search' if result.keyword_search else ''}"
        lines.append(f"retrieved {len(result.retrieved)} Chunks ({how}):")
        for chunk in result.retrieved:
            preview = " ".join(chunk.text.split())[:90]
            lines.append(f"  p{chunk.page} #{chunk.index} score {chunk.score:.3f}  {preview}")
    else:
        back_matter = (
            f", back matter cut from page {result.back_matter_from}"
            if result.back_matter_from
            else ""
        )
        lines.append(f"pages asked: {len(result.pages)}, failed: {len(errors)}{back_matter}")
    for outcome in errors:
        lines.append(f"  page {outcome.page}: {outcome.error}")

    lines.append("")
    lines.append(f"FOUND     reported={finding.reported} verified={finding.verified}")
    for value in finding.values:
        mark = "✓" if value.evidence.verified else "✗"
        lines.append(
            f"  {mark} p{value.evidence.page} {value.quantity.value} = {_number(value.value)} "
            f"{value.unit or ''} → {_number(value.normalized_value)}"
            f" | {value.material or '-'} | {value.conditions or '-'}"
        )
        lines.append(f'      "{value.evidence.quote}"{_from_figure(value.evidence)}')
    if finding.statement:
        mark = "✓" if finding.statement.evidence.verified else "✗"
        lines.append(f"  {mark} p{finding.statement.evidence.page} {finding.statement.text}")
        evidence = finding.statement.evidence
        lines.append(f'      "{evidence.quote}"{_from_figure(evidence)}')

    expected = result.expected
    if expected is None:
        lines.append("EXPECTED  (not in the Ground Truth)")
    elif not expected.known:
        lines.append("EXPECTED  (this Property was not assessed for this Document)")
    else:
        lines.append(f"EXPECTED  reported={expected.reported}")
        for quantity, numbers in expected.values.items():
            lines.append(f"  {quantity.value}: {', '.join(_number(n) for n in numbers)}")
    if result.langfuse_trace_url:
        lines.append(f"Trace: {result.langfuse_trace_url}")
    return "\n".join(lines)
