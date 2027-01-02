"""The full pipeline: PDFs -> Markdown Renditions -> Chunks -> Analysis Runs -> Benchmark.

The Pipeline only orders the stages, stops between them when cancelled and reports each one.
The work of each stage is done by its slice, given by the Workspace. Every stage reuses what
exists (Markdown files, Chunks, stored Findings) unless told to overwrite, so running the
pipeline again only does the missing work.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from analysis import (
    ASK_AGAIN_FIELD,
    KEYWORD_SEARCH_FIELD,
    PROMPT_NUMBERS_FIELD,
    AnalysisRun,
    AnalysisRunRequest,
    AnalysisRunService,
    FindingOutcome,
    FindingRef,
    ParameterOverrides,
    PromptNumbers,
    RunScope,
    TextChanges,
    check_ask_again,
    seed_in_use,
)
from benchmark import BenchmarkReport, BenchmarkService, NoGroundTruthInScope
from corpus import CorpusService
from ground_truth import GroundTruth
from indexing import CHUNKING_FIELD, IndexOutcome, RenditionIndexService
from infra.clock import utc_now
from infra.doi import normalize_doi
from pydantic import BaseModel, Field, model_validator
from text_extraction import (
    ExtractionMethod,
    FigureCounts,
    FileOutcome,
    MarkdownExtractionService,
    describe_ocr_unavailable,
)
from vocabulary import AnalysisMethod, Property, Rendition

StageName = Literal["scope", "extraction", "indexing", "analysis", "benchmark"]
StageState = Literal["completed", "partial", "failed", "skipped", "cancelled"]


class PipelineRequest(ParameterOverrides):
    renditions: list[Rendition] = Field(default_factory=lambda: [Rendition.OCR], min_length=1)
    methods: list[AnalysisMethod] = Field(
        default_factory=lambda: [AnalysisMethod.PROMPTED, AnalysisMethod.RETRIEVAL], min_length=1
    )
    properties: list[Property] = Field(default_factory=lambda: list(Property), min_length=1)
    dois: list[str] | None = Field(
        default=None,
        description="Documents; empty = every Document of the scope that has a PDF.",
    )
    scope: Literal["ground_truth", "corpus"] = Field(
        default="ground_truth",
        description=(
            "Without DOIs: ground_truth = the Ground Truth Documents, corpus = every Document "
            "(a Corpus Analysis). Ignored when DOIs are given."
        ),
    )
    model: str | None = Field(default=None, description="Chat model; empty = the default model.")
    chunking: str | None = Field(
        default=None,
        description=f"{CHUNKING_FIELD} Used by Indexing and the Retrieval Method only.",
    )
    keyword_search: bool = Field(default=False, description=KEYWORD_SEARCH_FIELD)
    prompt_numbers: PromptNumbers = Field(default_factory=dict, description=PROMPT_NUMBERS_FIELD)
    overwrite_extraction: bool = False
    overwrite_index: bool = False
    overwrite_findings: bool = Field(
        default=False,
        description=(
            "Ask again even when a matching Finding is stored; the new answer replaces it, also "
            "in the older runs that include it."
        ),
    )
    ask_again: bool = Field(default=False, description=ASK_AGAIN_FIELD)
    benchmark: bool = True

    @model_validator(mode="after")
    def _ask_again_possible(self) -> PipelineRequest:
        check_ask_again(self, ask_again=self.ask_again, overwrite=self.overwrite_findings)
        return self


class StageReport(BaseModel):
    name: StageName
    state: StageState
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class PipelineReport(BaseModel):
    id: str
    started_at: str
    finished_at: str | None = None
    state: Literal["running", "completed", "partial", "failed", "cancelled"] = "running"
    dois: list[str] = Field(default_factory=list)
    scope: RunScope = "ground_truth"
    missing_pdfs: list[str] = Field(
        default_factory=list, description="Requested Documents without a PDF in the source."
    )
    stages: list[StageReport] = Field(default_factory=list)
    run_ids: list[str] = Field(default_factory=list)
    benchmark: BenchmarkReport | None = None


class PipelineCancelled(Exception):
    pass


class PipelineEvents:
    """Callbacks for progress; all optional."""

    def __init__(
        self,
        on_stage: Callable[[StageReport], None] | None = None,
        on_extraction: Callable[[FileOutcome, int, int], None] | None = None,
        on_index: Callable[[IndexOutcome, int, int], None] | None = None,
        on_run_start: Callable[[AnalysisRun], None] | None = None,
        on_finding: Callable[[AnalysisRun, FindingOutcome], None] | None = None,
    ) -> None:
        self.on_stage = on_stage or (lambda stage: None)
        self.on_extraction = on_extraction
        self.on_index = on_index
        self.on_run_start = on_run_start or (lambda run: None)
        self.on_finding = on_finding


def _run_request(
    request: PipelineRequest,
    method: AnalysisMethod,
    rendition: Rendition,
    dois: list[str],
    scope: RunScope,
) -> AnalysisRunRequest:
    """One of the pipeline's Analysis Runs."""
    return AnalysisRunRequest(
        method=method,
        rendition=rendition,
        model=request.model,
        max_tokens=request.max_tokens,
        properties=request.properties,
        dois=dois,
        scope=scope,
        overwrite=request.overwrite_findings,
        ask_again=request.ask_again,
        chunking=request.chunking,
        keyword_search=request.keyword_search,
        prompt_numbers=request.prompt_numbers,
        # Passed on only when given, so a missing one stays no override and one
        # given as null stays "not sent".
        **request.nullable_overrides(),
    )


class Pipeline:
    """The stages, each done by the slice the Workspace hands in.

    - `corpus`: the source PDFs, and where Text Extraction writes the Markdown Renditions
    - `ground_truth`: the Documents in scope by default; None when there is none
    - `text_extraction(methods)`: a Text Extraction able to run these methods
    - `indexer(chunking)`: Indexing's indexer of that Chunk version (None: the default), only asked for when the retrieval method runs
    - `analysis_runs`: planning and executing Analysis Runs, and which Documents have a
      Rendition
    - `benchmark()`: the Benchmark, only asked for when there is a Ground Truth to score against
    """

    def __init__(
        self,
        *,
        corpus: CorpusService,
        ground_truth: GroundTruth | None,
        text_extraction: Callable[[list[ExtractionMethod]], MarkdownExtractionService],
        indexer: Callable[[str | None], RenditionIndexService],
        analysis_runs: AnalysisRunService,
        benchmark: Callable[[], BenchmarkService],
    ) -> None:
        self.corpus = corpus
        self.ground_truth = ground_truth
        self.text_extraction = text_extraction
        self.indexer = indexer
        self.analysis_runs = analysis_runs
        self.benchmark = benchmark

    # -- scope --------------------------------------------------------------

    def check(self, request: PipelineRequest) -> None:
        """NotConfigured when an Analysis Method of the request is not set up, ValueError when
        the Retrieval Method is asked for with an unknown Chunk version. A chosen Prompt Set
        Version that cannot be used is refused as when a run is planned."""
        for method in request.methods:
            self.analysis_runs.check(method, request.chunking)
        self.analysis_runs.chosen_versions(request.properties, request.prompt_numbers)

    def with_seed(self, request: PipelineRequest, dois: list[str]) -> PipelineRequest:
        """The request with the seed for all its Analysis Runs when they ask again. ValueError
        when it gives one that a Finding they would or may reuse has. A method or Rendition named
        twice counts once: its second run would find the first one's Findings."""
        if not request.ask_again:
            return request
        request = request.model_copy(
            update={
                "methods": list(dict.fromkeys(request.methods)),
                "renditions": list(dict.fromkeys(request.renditions)),
            }
        )
        if request.seed is None:
            return request.model_copy(update={"seed": self.analysis_runs.new_seed()})
        if self.matching_findings(request, dois):
            raise seed_in_use(request.seed)
        return request

    def matching_findings(self, request: PipelineRequest, dois: list[str]) -> list[FindingRef]:
        """The stored Findings that the Analysis Runs of the request would reuse, or replace when
        they overwrite, as far as can be told before the texts are extracted."""
        found: list[FindingRef] = []
        for rendition in request.renditions:
            available = self.analysis_runs.documents_with(rendition)
            changes = TextChanges(
                extracted=[
                    doi for doi in dois if request.overwrite_extraction or doi not in available
                ],
                reindexed=request.overwrite_index,
            )
            for method in request.methods:
                planned = _run_request(request, method, rendition, dois, self.run_scope(request))
                run, _, _ = self.analysis_runs.plan(planned, check_seed=False)
                found += self.analysis_runs.matching_findings(run, changes)
        return found

    def affected_findings(self, request: PipelineRequest, dois: list[str]) -> list[FindingRef]:
        """The stored Findings that the request can replace when it overwrites: also those from
        the old Chunks' text, which stays when cutting them again fails."""
        found = self.matching_findings(request, dois)
        if request.overwrite_index:
            kept_chunks = request.model_copy(update={"overwrite_index": False})
            found += self.matching_findings(kept_chunks, dois)
        return found

    def run_scope(self, request: PipelineRequest) -> RunScope:
        """The scope the pipeline's Analysis Runs record."""
        if request.dois:
            return "custom"
        if request.scope == "ground_truth" and self.ground_truth is None:
            return "corpus"  # without a Ground Truth, every Document is analysed
        return request.scope

    def source_pdfs(self) -> dict[str, Path]:
        source = self.corpus.source_root
        if not source.is_dir():
            raise FileNotFoundError(f"PDF source folder not found: {source}")
        return self.corpus.pdfs()

    def scope(self, request: PipelineRequest) -> tuple[list[str], list[str], dict[str, Path]]:
        """(Documents with a PDF, requested Documents without one, DOI -> PDF)."""
        pdfs = self.source_pdfs()
        if request.dois:
            wanted = list(dict.fromkeys(normalize_doi(d) for d in request.dois))
        elif self.ground_truth is not None and request.scope == "ground_truth":
            wanted = self.ground_truth.dois()
        else:
            wanted = sorted(pdfs)
        present = [doi for doi in wanted if doi in pdfs]
        missing = [doi for doi in wanted if doi not in pdfs]
        if not present:
            raise ValueError(
                f"none of the requested Documents has a PDF in {self.corpus.source_root}"
            )
        return present, missing, pdfs

    # -- run ----------------------------------------------------------------

    def run(
        self,
        request: PipelineRequest,
        events: PipelineEvents | None = None,
        should_stop: Callable[[], bool] = lambda: False,
        report: PipelineReport | None = None,
    ) -> PipelineReport:
        events = events or PipelineEvents()
        report = report or PipelineReport(id=uuid.uuid4().hex[:12], started_at=utc_now())
        current: StageName = "scope"
        stages: list[tuple[StageName, Callable[..., StageReport]]] = [
            ("extraction", self._extraction),
            ("indexing", self._indexing),
            ("analysis", self._analysis),
            ("benchmark", self._benchmark),
        ]
        try:
            dois, missing, pdfs = self.scope(request)
            report.dois, report.missing_pdfs = dois, missing
            report.scope = self.run_scope(request)
            for current, stage in stages:
                if should_stop():
                    raise PipelineCancelled
                result = stage(request, report, pdfs, events, should_stop)
                report.stages.append(result)
                events.on_stage(result)
                if result.state == "cancelled":
                    raise PipelineCancelled
        except PipelineCancelled:
            report.state = "cancelled"
        except Exception as exc:
            report.stages.append(StageReport(name=current, state="failed", message=str(exc)))
            report.state = "failed"
        else:
            states = {stage.state for stage in report.stages}
            report.state = "partial" if states & {"partial", "failed"} else "completed"
        report.finished_at = utc_now()
        return report

    def _extraction(self, request, report, pdfs, events, should_stop) -> StageReport:
        methods = [ExtractionMethod(r.value) for r in request.renditions]
        extractor = self.text_extraction(methods)
        files = [pdfs[doi] for doi in report.dois]
        output = self.corpus.extracted_root
        result = extractor.extract_files(
            files,
            output,
            methods,
            overwrite=request.overwrite_extraction,
            on_progress=events.on_extraction,
            trace_session=report.id,  # the pipeline's OCR Traces share its Session
        )
        # The Document page reads failures from the merged report.
        extractor.write_report(output, result)
        counts = result.summary()
        failed = [o for o in result.outcomes if o.status == "failed"]
        message = (
            f"{counts['written']} written, {counts['skipped']} already there, "
            f"{counts['failed']} failed."
        )
        if figures := FigureCounts.total(result.outcomes):
            message += f" Figures: {figures.describe()}."
        if first := next((o for o in failed if o.method.uses_ocr_model), None):
            message += " OCR: " + describe_ocr_unavailable(Exception(first.error or ""))
        return StageReport(
            name="extraction",
            state="partial" if failed else "completed",
            message=message,
            details={
                "summary": counts,
                "failed": [o.model_dump(mode="json") for o in failed],
            },
        )

    def _indexing(self, request, report, pdfs, events, should_stop) -> StageReport:
        if AnalysisMethod.RETRIEVAL not in request.methods:
            return StageReport(name="indexing", state="skipped", message="No retrieval method.")
        indexer = self.indexer(request.chunking)
        details: dict[str, Any] = {}
        failed = 0
        for rendition in request.renditions:
            if should_stop():
                return StageReport(name="indexing", state="cancelled", details=details)
            outcomes = indexer.index_many(
                rendition, report.dois, request.overwrite_index, events.on_index
            )
            counts = {
                s: sum(1 for o in outcomes if o.status == s)
                for s in ("indexed", "skipped", "failed")
            }
            failed += counts["failed"]
            details[rendition.value] = {
                "summary": counts,
                "failed": [o.model_dump(mode="json") for o in outcomes if o.status == "failed"],
            }
        message = "; ".join(
            f"{name}: {d['summary']['indexed']} indexed, {d['summary']['skipped']} already there, "
            f"{d['summary']['failed']} failed"
            for name, d in details.items()
        )
        return StageReport(
            name="indexing",
            state="partial" if failed else "completed",
            message=message,
            details=details,
        )

    def _analysis(self, request, report, pdfs, events, should_stop) -> StageReport:
        runs: list[dict[str, Any]] = []
        state: StageState = "completed"
        for method in request.methods:
            for rendition in request.renditions:
                if should_stop():
                    return StageReport(name="analysis", state="cancelled", details={"runs": runs})
                available = self.analysis_runs.documents_with(rendition)
                dois = [doi for doi in report.dois if doi in available]
                if not dois:
                    runs.append(
                        {
                            "method": method.value,
                            "rendition": rendition.value,
                            "state": "skipped",
                            "message": f"no Document has a {rendition.value} Rendition",
                        }
                    )
                    state = "partial"
                    continue
                run_request = _run_request(request, method, rendition, dois, report.scope)
                # `with_seed` checked the seed. A Document whose text turned out to be one that
                # has Findings with it after all then loses only its own Findings.
                run, prompt_sets, asker = self.analysis_runs.plan(run_request, check_seed=False)
                events.on_run_start(run)
                run = self.analysis_runs.execute(
                    run,
                    prompt_sets,
                    asker,
                    stored_findings=run_request.stored_findings,
                    on_progress=events.on_finding,
                    should_stop=should_stop,
                )
                report.run_ids.append(run.id)
                runs.append(
                    {
                        "id": run.id,
                        "method": method.value,
                        "rendition": rendition.value,
                        "state": run.state,
                        "summary": run.summary(),
                        "message": run.message,
                    }
                )
                if run.state == "cancelled":
                    return StageReport(name="analysis", state="cancelled", details={"runs": runs})
                if run.state != "completed" or run.summary()["failed"]:
                    state = "partial"
        message = "; ".join(
            f"{r['method']}/{r['rendition']}: {(r.get('message') or r['state']).rstrip('.')}"
            for r in runs
        )
        return StageReport(name="analysis", state=state, message=message, details={"runs": runs})

    def _benchmark(self, request, report, pdfs, events, should_stop) -> StageReport:
        if not request.benchmark:
            return StageReport(name="benchmark", state="skipped", message="Not requested.")
        if self.ground_truth is None:
            return StageReport(name="benchmark", state="skipped", message="No Ground Truth.")
        if not report.run_ids:
            return StageReport(name="benchmark", state="skipped", message="No runs to score.")
        try:
            report.benchmark = self.benchmark().benchmark(report.run_ids)
        except NoGroundTruthInScope as exc:
            return StageReport(name="benchmark", state="skipped", message=f"{exc}.")
        return StageReport(
            name="benchmark",
            state="completed",
            message=f"{len(report.benchmark.rows)} run x Property rows scored.",
        )
