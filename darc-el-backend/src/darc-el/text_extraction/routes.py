"""HTTP routes of Text Extraction: start a batch, read its status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .models import BatchExtractionRequest, ExtractionMethod
from .operation import KIND, start

router = APIRouter()


@router.post(
    "/extract/batch",
    status_code=202,
    summary="Extract PDFs to Markdown",
    description=(
        "Starts a background job that turns every PDF in `source_dir` (or only the Documents in "
        "`dois`) into Markdown, one file per PDF and method, at `<output_dir>/<method>/<stem>.md`. "
        "Paths are relative to the EXTRACTION_SOURCE_ROOT and EXTRACTION_OUTPUT_ROOT folders. "
        "Existing files are skipped unless `overwrite` is true. Outcomes are merged into "
        "`<output_dir>/_report.json`. Poll GET /extract/status for progress."
    ),
    response_description="The started job.",
    responses={
        400: {"description": "A folder escapes its root, or a DOI has no PDF."},
        404: {"description": "The source folder does not exist."},
        409: {
            "description": "Text Extraction, Indexing, a pipeline or an Analysis Run is running."
        },
    },
)
async def extract_batch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    return await _launch(request, payload)


@router.get(
    "/extract/status",
    summary="Get extraction status",
    description="Progress of the current or last PDF-to-Markdown extraction job.",
    response_description="Extraction job status.",
)
def extract_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))


async def start_text_extraction(
    request: Request, methods: list[str], dois: list[str]
) -> dict[str, Any]:
    """Start Text Extraction of these Documents, e.g. right after they were uploaded.

    The app's setup hands this to the Corpus routes as `app.state.start_text_extraction`."""
    payload = BatchExtractionRequest(
        methods=[ExtractionMethod(method) for method in methods], dois=dois
    )
    return await _launch(request, payload)


async def _launch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    """Start Text Extraction as the server's Background Operation, with its own Workspace."""
    state = request.app.state
    return await state.operations.launch(KIND, state.workspace, start(payload))
