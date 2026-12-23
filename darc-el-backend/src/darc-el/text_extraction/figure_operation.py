""" "Read figures" as a Background Operation: makes the `ocr_figures` Rendition of every Document
with an `ocr` one, without repeating its OCR. The `ocr` Rendition is never changed.

Documents whose figures are read are skipped, so it continues where a cancel or a failure left it.
One made from an earlier OCR is made again; where images failed, only those are tried again.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol

from corpus import RenditionStore, document_pdfs, require_migrated_ocr
from infra.background_operations import Launch, OperationInterface
from infra.doi import normalize_doi
from pydantic import BaseModel, Field
from vocabulary import Rendition

from .markdown import StopExtraction
from .models import BatchExtractionReport, ExtractionMethod, FigureCounts, FileOutcome
from .operation import ExtractionWorkspace

FIGURES_KIND = "figures"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FigureReadingRequest(BaseModel):
    dois: list[str] | None = Field(
        default=None, description="Only these Documents; empty = every one with an ocr Rendition."
    )


class FigureWorkspace(ExtractionWorkspace, Protocol):
    """What reading figures needs from the Workspace."""

    def renditions(self) -> RenditionStore: ...


def start_figures(request: FigureReadingRequest) -> Callable[[FigureWorkspace], Launch]:
    """The setup step of "Read figures". It raises ValueError when a requested Document has no
    `ocr` Rendition or no PDF, or OCR texts in the old layout are not migrated yet."""

    def setup(workspace: FigureWorkspace) -> Launch:
        require_migrated_ocr(workspace.extracted_root)
        available = workspace.renditions().available(Rendition.OCR)
        existing = workspace.renditions().available(Rendition.OCR_FIGURES)
        extracted_root = workspace.extracted_root
        pdfs = document_pdfs(workspace.source_root, workspace.doi_overrides)
        if request.dois:
            dois = list(dict.fromkeys(normalize_doi(doi) for doi in request.dois))
            for what, found in (("ocr Rendition", available), ("PDF", pdfs)):
                if missing := [doi for doi in dois if doi not in found]:
                    raise ValueError(f"No {what} for: {', '.join(missing)}")
        else:
            dois = [doi for doi in available if doi in pdfs]
        service = workspace.text_extraction_service([ExtractionMethod.OCR_FIGURES])
        ocr = service.ocr_service.figure_parameters()

        def work(operation: OperationInterface) -> dict[str, Any]:
            outcomes: list[FileOutcome] = []
            aborted_reason: str | None = None
            started_at = _now_iso()

            def stop_if_cancelled() -> None:
                if operation.cancelled():
                    raise StopExtraction

            def read(doi: str) -> FileOutcome:
                nonlocal aborted_reason
                pdf = pdfs[doi]
                target = existing.get(doi) or service.target_path(
                    extracted_root, ExtractionMethod.OCR_FIGURES, pdf
                )

                def before_figure(number: int, total: int) -> None:
                    operation.update(current=f"{doi}, figure {number} of {total}")
                    stop_if_cancelled()

                outcome, server_down = service.read_figures(
                    pdf,
                    available[doi],
                    target,
                    before_figure,
                    aborted_reason=aborted_reason,
                    trace_session=operation.id,
                )
                if server_down:
                    aborted_reason = f"Skipped after earlier failure: {outcome.error}"
                return outcome

            stopped = False
            try:
                for doi in dois:
                    stop_if_cancelled()
                    outcomes.append(read(doi))
                    operation.progress(
                        outcomes[-1].model_dump(mode="json"),
                        done=len(outcomes),
                        total=len(dois),
                        current=doi,
                    )
            except StopExtraction:
                stopped = True
            # Kept like a Text Extraction's: a success here ends an earlier failure.
            report = BatchExtractionReport(
                source_dir=str(workspace.source_root),
                output_dir=str(extracted_root),
                started_at=started_at,
                finished_at=_now_iso(),
                total=len(dois),
                outcomes=outcomes,
            )
            service.write_report(extracted_root, report)
            return _result(outcomes, len(dois), stopped)

        return Launch(
            work,
            fields={
                "dois": list(request.dois or []),
                "done": 0,
                "total": len(dois),
                "recent": [],
                "summary": None,
                "ocr": ocr,
            },
            message="Reading figures started.",
            reply={"status": "started", "dois": request.dois, "documents": len(dois), "ocr": ocr},
        )

    return setup


def _result(outcomes: list[FileOutcome], total: int, stopped: bool) -> dict[str, Any]:
    def count(status: str) -> int:
        return sum(outcome.status == status for outcome in outcomes)

    figures = FigureCounts.total(outcomes) or FigureCounts(read=0, values=0, failed=0)
    summary = {
        "total": total,
        "written": count("written"),
        "skipped": count("skipped"),
        "failed": count("failed"),
        "figures": figures.read,
        "figure_values": figures.values,
        "failed_figures": figures.failed,
    }
    message = (
        f"{summary['written']} Documents written ({figures.describe()}), "
        f"{summary['skipped']} skipped, {summary['failed']} failed."
    )
    if figures.failed:
        message += f" Read figures again to retry the {figures.failed} image(s) that failed."
    if stopped:
        message = f"Cancelled after {len(outcomes)} of {total}: {message}"
        return {"state": "cancelled", "summary": summary, "message": message}
    return {"summary": summary, "message": message}
