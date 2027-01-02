"""HTTP routes of the Corpus: list, read and delete Documents, upload PDFs, the upload status.

An upload can start Text Extraction, which is a slice above the Corpus. The route asks for it
through `app.state.start_text_extraction(request, methods, dois)`, which the app's
setup wires to Text Extraction, so the Corpus imports no other slice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from infra.background_operations import OperationBusy
from infra.clock import utc_now
from infra.errors import DOMAIN_ERRORS, NotFound
from vocabulary import Rendition

from .documents import DuplicateDocument, UploadRejected

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from starlette.types import Receive, Scope, Send

router = APIRouter()


class PdfResponse(FileResponse):
    """Answers 404, not 500, when the file was deleted since the route found it. FileResponse opens
    it only once the route has returned, so the route itself can't tell."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except RuntimeError as exc:
            # What FileResponse raises for a missing file, and for other failures without this cause.
            if not isinstance(exc.__context__, FileNotFoundError):
                raise
            raise NotFound(f"{self.filename} has been deleted") from exc


def default_upload_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "item_count": None,
        "message": "No uploads have been requested yet.",
    }


def _set_upload_status(request: Request, **updates: object | None) -> None:
    request.app.state.upload_status.update(updates)


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


@router.get(
    "/upload/status",
    summary="Get upload status",
    description="Returns the latest state for document upload and ingestion.",
    response_description="Current upload status payload.",
)
def upload_status(request: Request) -> dict[str, object | None]:
    return dict(request.app.state.upload_status)


@router.get(
    "/documents",
    summary="List Documents",
    description=(
        "Every Document: a PDF in EXTRACTION_SOURCE_ROOT named after its DOI. Per Rendition "
        "(pypdf, ocr, ocr_figures) it gives the Text Extraction state (exists, missing, failed) and the "
        "Indexing state (indexed, not_indexed, failed, stale; unknown when Neo4j is unavailable or "
        "no embedding model is configured) of the default Chunk version with the current "
        "embedding model. `other_chunk_sets` gives the state of the Chunks kept beside those. "
        "For ocr_figures, `extraction.from_earlier_ocr` is true when it was made from another "
        "text than `ocr` now has, null when that can't be told. "
        "`possibly_incomplete` is true when the PDF has only one page, null when no Rendition "
        "says how many it has."
    ),
    response_description="Documents, their count, and why indexing states are unknown (if so).",
)
def list_documents(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        listing = workspace.corpus().list_documents()
    return {
        "documents": [document.model_dump(mode="json") for document in listing.documents],
        "count": len(listing.documents),
        "index_error": listing.index_error,
    }


@router.get(
    "/documents/{doi:path}/renditions/{rendition}",
    summary="Read a Markdown Rendition",
    description="The Markdown file Text Extraction wrote for this Document and Rendition.",
    response_class=PlainTextResponse,
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "No such Document or Rendition."},
    },
)
def read_rendition(request: Request, doi: str, rendition: Rendition) -> PlainTextResponse:
    with _workspace(request) as workspace:
        path = workspace.corpus().rendition_path(doi, rendition)
    if path is None:
        raise NotFound(f"No {rendition.value} Rendition for {doi}")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")


@router.get(
    "/documents/{doi:path}/pdf",
    summary="Read a Document's PDF",
    description="The PDF as stored, under its file name, for a browser to show rather than save.",
    response_class=PdfResponse,
    responses={
        200: {"content": {"application/pdf": {}}},
        400: {"description": "Not a DOI."},
        404: {"description": "No such Document."},
    },
)
def read_pdf(request: Request, doi: str) -> PdfResponse:
    with _workspace(request) as workspace:
        path = workspace.corpus().pdf_path(doi)
    if path is None:
        raise NotFound(f"No Document {doi}")
    return PdfResponse(
        path,
        media_type="application/pdf",
        filename=path.name,
        content_disposition_type="inline",
        # Without it a browser may show its old copy after the Document was replaced.
        headers={"Cache-Control": "no-cache"},
    )


@router.delete(
    "/documents/{doi:path}",
    summary="Delete a Document",
    description=(
        "Removes the Document's PDF, its Markdown Renditions, its Text Extraction Outcomes and "
        "its Chunks. Property Findings of past Analysis Runs are kept."
    ),
    response_description="What was removed.",
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "No such Document."},
        409: {"description": "A Background Operation or a save of server settings is running."},
    },
)
def delete_document(request: Request, doi: str) -> dict[str, Any]:
    # The server's single-slot rule: nothing may read a Document while it is deleted.
    busy = request.app.state.operations.busy()
    if busy:
        raise OperationBusy(f"{busy} is running")
    with _workspace(request) as workspace:
        return workspace.corpus().delete(doi)


@router.post(
    "/upload",
    summary="Upload PDFs as Documents",
    description=(
        "Stores each PDF in EXTRACTION_SOURCE_ROOT as `<DOI with / as _>.pdf`. The DOI comes "
        "from the `doi` field (one file only) or from the file name. Files that are not PDFs, "
        "have no DOI, or whose Document already exists are rejected. With `extract`, Text "
        "Extraction of the stored Documents starts in the background (GET /extract/status)."
    ),
    response_description="Outcome per file and whether extraction was started.",
    responses={400: {"description": "No files, or a DOI field with several files."}},
)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF files named after their DOI."),
    doi: str | None = Form(None, description="DOI of the file, when its name is not one."),
    extract: list[Rendition] | None = Form(
        None, description="Text Extraction Methods to run after storing."
    ),
) -> dict[str, Any]:
    if not files:
        raise ValueError("At least one file is required")
    if doi and doi.strip() and len(files) > 1:
        raise ValueError("A DOI can only be given for a single file")

    with _workspace(request) as workspace:
        corpus = workspace.corpus()
    _set_upload_status(
        request,
        state="running",
        updated_at=utc_now(),
        item_count=len(files),
        message="Upload in progress.",
    )
    results: list[dict[str, Any]] = []
    stored: list[str] = []
    for upload_file in files:
        file_name = upload_file.filename or "uploaded-file"
        try:
            data = await upload_file.read()
            stored_doi, path = corpus.store_upload(file_name, data, doi)
        except UploadRejected as exc:
            results.append(
                {
                    "file_name": file_name,
                    "status": "duplicate" if isinstance(exc, DuplicateDocument) else "rejected",
                    "error": str(exc),
                }
            )
            continue
        stored.append(stored_doi)
        results.append(
            {"file_name": file_name, "status": "stored", "doi": stored_doi, "stored_as": path.name}
        )

    extraction: dict[str, Any] = {"status": "not_requested"}
    if extract and stored:
        try:
            extraction = await request.app.state.start_text_extraction(
                request, [method.value for method in extract], stored
            )
        except DOMAIN_ERRORS as exc:
            extraction = {"status": "not_started", "reason": getattr(exc, "detail", str(exc))}

    failed = len(files) - len(stored)
    if not stored:
        state, message = "failed", "No file was stored."
    elif failed:
        state, message = "partial", f"Stored {len(stored)} of {len(files)} file(s)."
    else:
        state, message = "completed", f"Stored {len(stored)} file(s)."
    _set_upload_status(
        request, state=state, updated_at=utc_now(), item_count=len(stored), message=message
    )
    return {
        "status": state,
        "message": message,
        "file_count": len(files),
        "stored_count": len(stored),
        "failed_count": failed,
        "files": results,
        "extraction": extraction,
    }
