"""HTTP routes of the Pipeline: start it, read its status, cancel it."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .operation import KIND, start
from .stages import PipelineRequest

router = APIRouter()


@router.post(
    "/pipeline",
    status_code=202,
    summary="Run the full pipeline",
    description=(
        "In the background: Text Extraction of the PDFs in EXTRACTION_SOURCE_ROOT, indexing of the "
        "Rendition Chunks (retrieval), one Analysis Run per method x Rendition and the Benchmark. "
        "Every stage reuses existing Markdown, Chunks and Findings unless told to overwrite. "
        "Poll GET /pipeline/status."
    ),
    responses={
        400: {
            "description": "No Documents with a PDF, invalid Prompt Set, unknown Chunk version, "
            "or a `prompt_numbers` Property that is not in the request."
        },
        404: {"description": "The PDF source folder or a Prompt Set Version asked for is missing."},
        409: {
            "description": "A pipeline, an Analysis Run, Text Extraction or Indexing is running."
        },
        502: {
            "description": "Neo4j could not be set up, or the retrieval method is not configured."
        },
        503: {"description": "Neo4j cannot be reached."},
    },
)
async def start_pipeline(request: Request, payload: PipelineRequest) -> dict[str, Any]:
    state = request.app.state
    return await state.operations.launch(KIND, state.workspace, start(payload))


@router.get(
    "/pipeline/status",
    summary="Get pipeline status",
    description="Stage, progress, finished stages, run ids and (at the end) the benchmark table.",
)
def pipeline_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))


@router.post(
    "/pipeline/cancel",
    summary="Cancel the running pipeline",
    description="Stops after the file, Document or Finding being worked on; finished work is kept.",
    responses={409: {"description": "No pipeline is running."}},
)
def cancel_pipeline(request: Request) -> dict[str, Any]:
    operations = request.app.state.operations
    operations.cancel(KIND)
    return {"status": "cancelling", "pipeline_id": operations.status(KIND).get("pipeline_id")}
