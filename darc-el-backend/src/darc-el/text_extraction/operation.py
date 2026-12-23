"""Text Extraction as a Background Operation.

`start(request)` returns the setup step. Given a Workspace, the setup checks the folders and the
DOIs, then returns the launch description: the work, its first status fields, the start message
and the reply. The work reports through the operation interface (update, progress, cancelled),
so the server's runner, the CLI's printing operation and a test's recording fake all run it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from corpus import (
    EXTRACTION_OUTPUT_ROOT_ENV,
    EXTRACTION_SOURCE_ROOT_ENV,
    document_pdfs,
    folder_inside,
    require_migrated_ocr,
)
from infra.background_operations import Launch, OperationInterface
from infra.doi import normalize_doi

from .markdown import MarkdownExtractionService, StopExtraction
from .models import (
    BatchExtractionReport,
    BatchExtractionRequest,
    ExtractionMethod,
    FigureCounts,
    FileOutcome,
)
from .outcomes import TextExtractionOutcomes

KIND = "extraction"


class SourceFolderMissing(FileNotFoundError):
    """The source folder of a Text Extraction request does not exist."""

    def __init__(self, folder: Path) -> None:
        super().__init__(f"Source folder not found: {folder}")
        self.folder = folder


class ExtractionWorkspace(Protocol):
    """What Text Extraction needs from the Workspace."""

    @property
    def source_root(self) -> Path: ...

    @property
    def extracted_root(self) -> Path: ...

    @property
    def doi_overrides(self) -> Mapping[str, str]: ...

    def text_extraction_service(
        self,
        methods: list[ExtractionMethod],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_timeout: float | None = None,
    ) -> MarkdownExtractionService:
        """The OCR overrides apply to `ocr` and `ocr_figures` only; a value not given is the registry's."""
        ...


def start(request: BatchExtractionRequest) -> Callable[[ExtractionWorkspace], Launch]:
    """The setup step of a Text Extraction for `request`.

    The setup raises ValueError when a folder leaves its root, a DOI has no PDF or OCR is asked
    for before the OCR texts in the old layout are migrated, and
    SourceFolderMissing when the source folder does not exist.
    """

    def setup(workspace: ExtractionWorkspace) -> Launch:
        source_dir = folder_inside(
            workspace.source_root, request.source_dir, "source_dir", EXTRACTION_SOURCE_ROOT_ENV
        )
        output_dir = folder_inside(
            workspace.extracted_root, request.output_dir, "output_dir", EXTRACTION_OUTPUT_ROOT_ENV
        )
        if not source_dir.is_dir():
            raise SourceFolderMissing(source_dir)
        if any(method.uses_ocr_model for method in request.methods):
            require_migrated_ocr(output_dir)
        pdfs = _requested_pdfs(request, source_dir, output_dir, workspace)
        service = workspace.text_extraction_service(
            request.methods,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            request_timeout=request.request_timeout,
        )
        methods = [method.value for method in request.methods]
        # The effective OCR model and Model Parameters; recorded only when it is used.
        ocr_record = (
            {"ocr": service.ocr_service.model_parameters()}
            if any(method.uses_ocr_model for method in request.methods)
            else {}
        )

        def work(operation: OperationInterface) -> dict[str, Any]:
            stopped = False

            def on_progress(outcome: FileOutcome, done: int, total: int) -> None:
                nonlocal stopped
                operation.progress(
                    outcome.model_dump(mode="json"),
                    done=done,
                    total=total,
                    current=f"{outcome.method.value}:{outcome.source}",
                )
                if done < total and operation.cancelled():
                    stopped = True
                    raise StopExtraction

            report = _extract(
                service, request, source_dir, output_dir, pdfs, on_progress, operation.id
            )
            return {
                **_result(report, TextExtractionOutcomes(output_dir).path, stopped),
                **ocr_record,
            }

        return Launch(
            work,
            fields={
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "methods": methods,
                "dois": list(request.dois or []),
                "overwrite": request.overwrite,
                "done": 0,
                "total": None,
                "recent": [],
                "summary": None,
                **ocr_record,
            },
            message="Extraction started.",
            reply={
                "status": "started",
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "methods": methods,
                "dois": request.dois,
                "overwrite": request.overwrite,
                **ocr_record,
            },
        )

    return setup


def _requested_pdfs(
    request: BatchExtractionRequest,
    source_dir: Path,
    output_dir: Path,
    workspace: ExtractionWorkspace,
) -> list[Path] | None:
    """The PDFs of the requested Documents, or None for every PDF in the source folder.

    The DOI overrides are only read when DOIs were requested.
    """
    if not request.dois:
        return None
    available = document_pdfs(source_dir, workspace.doi_overrides)
    wanted = list(dict.fromkeys(normalize_doi(doi) for doi in request.dois))
    unknown = [doi for doi in wanted if doi not in available]
    if unknown:
        raise ValueError(f"No PDF for: {', '.join(unknown)}")
    return [available[doi] for doi in wanted]


def _extract(
    service: MarkdownExtractionService,
    request: BatchExtractionRequest,
    source_dir: Path,
    output_dir: Path,
    pdfs: list[Path] | None,
    on_progress: Callable[[FileOutcome, int, int], None],
    operation_id: str,
) -> BatchExtractionReport:
    """The Documents' Traces go in the Session of this operation."""
    if pdfs is None:
        return service.extract_directory(
            source_dir,
            output_dir,
            request.methods,
            request.overwrite,
            on_progress,
            trace_session=operation_id,
        )
    report = service.extract_files(
        pdfs,
        output_dir,
        request.methods,
        request.overwrite,
        on_progress,
        trace_session=operation_id,
    )
    service.write_report(output_dir, report)
    return report


def _result(report: BatchExtractionReport, outcomes_path: Path, stopped: bool) -> dict[str, Any]:
    summary = report.summary()
    message = (
        f"{summary['written']} written, {summary['skipped']} skipped, "
        f"{summary['failed']} failed. Full report: {outcomes_path}"
    )
    figures = FigureCounts.total(report.outcomes)
    if figures:
        message += f". Figures: {figures.describe()}"
    if stopped:
        done = len(report.outcomes)
        return {
            "state": "cancelled",
            "summary": summary,
            "message": f"Cancelled after {done} of {summary['total']}: {message}",
        }
    return {"summary": summary, "message": message}
