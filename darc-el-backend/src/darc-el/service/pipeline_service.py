"""The full pipeline: PDFs -> Markdown Renditions -> Chunks -> Analysis Runs -> Benchmark.

Every stage reuses what exists (Markdown files, Chunks, stored Findings) unless told
to overwrite, so running the pipeline again only does the missing work.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from core.doi import doi_from_file_stem, normalize_doi
from core.extraction import ExtractionMethod, FileOutcome
from core.property_analysis import (
    AnalysisMethod,
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    Property,
    Rendition,
    RunScope,
)
from pydantic import BaseModel, Field
from service.analysis_run_service import AnalysisRunService
from service.benchmark_service import BenchmarkReport, BenchmarkService
from service.ground_truth_service import GroundTruth
from service.ocr_service import describe_ocr_unavailable
from service.prompt_set_service import excluded_dois, load_prompt_sets

StageName = Literal["scope", "extraction", "indexing", "analysis", "benchmark"]
StageState = Literal["completed", "partial", "failed", "skipped", "cancelled"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineRequest(BaseModel):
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
    overwrite_extraction: bool = False
    overwrite_index: bool = False
    overwrite_findings: bool = False
    benchmark: bool = True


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
        on_index: Callable[[Any, int, int], None] | None = None,
        on_run_start: Callable[[AnalysisRun], None] | None = None,
        on_finding: Callable[[AnalysisRun, FindingOutcome], None] | None = None,
    ) -> None:
        self.on_stage = on_stage or (lambda stage: None)
        self.on_extraction = on_extraction
        self.on_index = on_index
        self.on_run_start = on_run_start or (lambda run: None)
        self.on_finding = on_finding


def run_scope(request: PipelineRequest, ground_truth: GroundTruth | None) -> RunScope:
    """The scope the pipeline's Analysis Runs record."""
    if request.dois:
        return "custom"
    if request.scope == "ground_truth" and ground_truth is None:
        return "corpus"  # without a Ground Truth, every Document is analysed
    return request.scope


class PipelineService:
    def __init__(
        self,
        source_dir: Path,
        extracted_root: Path,
        extractor_factory: Callable[[list[ExtractionMethod]], Any],
        run_service: AnalysisRunService,
        ground_truth: GroundTruth | None,
        prompts_dir: Path,
        doi_overrides: dict[str, str] | None = None,
    ) -> None:
        """`extractor_factory(methods)` returns a MarkdownExtractionService able to run them."""
        self.source_dir = source_dir
        self.extracted_root = extracted_root
        self.extractor_factory = extractor_factory
        self.run_service = run_service
        self.ground_truth = ground_truth
        self.prompts_dir = prompts_dir
        self.doi_overrides = doi_overrides or {}

    # -- scope --------------------------------------------------------------

    def source_pdfs(self) -> dict[str, Path]:
        if not self.source_dir.is_dir():
            raise FileNotFoundError(f"PDF source folder not found: {self.source_dir}")
        found: dict[str, Path] = {}
        for path in sorted(self.source_dir.glob("*.pdf")):
            try:
                found[doi_from_file_stem(path.stem, self.doi_overrides)] = path
            except ValueError:
                continue
        return found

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
            raise ValueError(f"none of the requested Documents has a PDF in {self.source_dir}")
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
        report = report or PipelineReport(id=uuid.uuid4().hex[:12], started_at=_now_iso())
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
            report.scope = run_scope(request, self.ground_truth)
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
        report.finished_at = _now_iso()
        return report

    def _extraction(self, request, report, pdfs, events, should_stop) -> StageReport:
        methods = [ExtractionMethod(r.value) for r in request.renditions]
        extractor = self.extractor_factory(methods)
        files = [pdfs[doi] for doi in report.dois]
        result = extractor.extract_files(
            files,
            self.extracted_root,
            methods,
            overwrite=request.overwrite_extraction,
            on_progress=events.on_extraction,
        )
        # The Document page reads failures from the merged report.
        extractor.write_report(self.extracted_root, result)
        counts = result.summary()
        failed = [o for o in result.outcomes if o.status == "failed"]
        message = (
            f"{counts['written']} written, {counts['skipped']} already there, "
            f"{counts['failed']} failed."
        )
        if any(o.method is ExtractionMethod.OCR for o in failed):
            first = next(o for o in failed if o.method is ExtractionMethod.OCR)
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
        indexer = self.run_service.methods.indexer()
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
                available = self.run_service.renditions.available(rendition)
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
                run_request = AnalysisRunRequest(
                    method=method,
                    rendition=rendition,
                    model=request.model,
                    properties=request.properties,
                    dois=dois,
                    scope=report.scope,
                    overwrite=request.overwrite_findings,
                )
                run, prompt_sets, asker = self.run_service.plan(run_request)
                events.on_run_start(run)
                run = self.run_service.execute(
                    run,
                    prompt_sets,
                    asker,
                    overwrite=request.overwrite_findings,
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
        excluded = excluded_dois(load_prompt_sets(self.prompts_dir).values())
        service = BenchmarkService(self.run_service.store, self.ground_truth, excluded)
        report.benchmark = service.benchmark(report.run_ids)
        return StageReport(
            name="benchmark",
            state="completed",
            message=f"{len(report.benchmark.rows)} run x Property rows scored.",
        )
