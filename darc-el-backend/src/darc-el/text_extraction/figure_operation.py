""" "Read figures" as a Background Operation: adds the values printed in figures to the `ocr`
Renditions that exist, without repeating their OCR.

Documents whose figures are read are skipped, so it continues where a cancel or a failure left it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from corpus import RenditionStore, document_pdfs
from infra.background_operations import Launch, OperationInterface
from infra.doi import normalize_doi
from pydantic import BaseModel, Field
from vocabulary import Rendition

from .markdown import StopExtraction
from .models import ExtractionMethod, FigureCounts, FileOutcome
from .operation import ExtractionWorkspace

FIGURES_KIND = "figures"


class FigureReadingRequest(BaseModel):
    dois: list[str] | None = Field(
        default=None, description="Only these Documents; empty = every one with an ocr Rendition."
    )


class FigureWorkspace(ExtractionWorkspace, Protocol):
    """What reading figures needs from the Workspace."""

    def renditions(self) -> RenditionStore: ...


def start_figures(request: FigureReadingRequest) -> Callable[[FigureWorkspace], Launch]:
    """The setup step of "Read figures". It raises ValueError when a requested Document has no
    `ocr` Rendition or no PDF."""

    def setup(workspace: FigureWorkspace) -> Launch:
        available = workspace.renditions().available(Rendition.OCR)
        pdfs = document_pdfs(workspace.source_root, workspace.doi_overrides)
        if request.dois:
            dois = list(dict.fromkeys(normalize_doi(doi) for doi in request.dois))
            for what, found in (("ocr Rendition", available), ("PDF", pdfs)):
                if missing := [doi for doi in dois if doi not in found]:
                    raise ValueError(f"No {what} for: {', '.join(missing)}")
        else:
            dois = [doi for doi in available if doi in pdfs]
        service = workspace.text_extraction_service([ExtractionMethod.OCR])
        ocr = service.ocr_service.figure_parameters()

        def work(operation: OperationInterface) -> dict[str, Any]:
            outcomes: list[FileOutcome] = []
            unreachable: str | None = None

            def stop_if_cancelled() -> None:
                if operation.cancelled():
                    raise StopExtraction

            def read(doi: str, target: Path) -> FileOutcome:
                nonlocal unreachable
                if unreachable is not None:
                    return FileOutcome(
                        source=pdfs[doi].name,
                        method=ExtractionMethod.OCR,
                        status="failed",
                        error=f"Skipped after earlier failure: {unreachable}",
                    )

                def before_figure(number: int, total: int) -> None:
                    operation.update(current=f"{doi}, figure {number} of {total}")
                    stop_if_cancelled()

                outcome, server_down = service.read_figures(
                    pdfs[doi], target, before_figure, trace_session=operation.id
                )
                if server_down:
                    unreachable = outcome.error
                return outcome

            stopped = False
            try:
                for doi in dois:
                    stop_if_cancelled()
                    outcomes.append(read(doi, available[doi]))
                    operation.progress(
                        outcomes[-1].model_dump(mode="json"),
                        done=len(outcomes),
                        total=len(dois),
                        current=doi,
                    )
            except StopExtraction:
                stopped = True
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
