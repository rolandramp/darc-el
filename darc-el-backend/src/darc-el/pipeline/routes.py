"""HTTP routes of the Pipeline: start it, read its status, cancel it."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from infra.errors import upstream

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
        "Every stage reuses existing Markdown, Chunks and Findings unless told to overwrite. With "
        "`ask_again` the stored Findings are neither reused nor replaced: every Analysis Run gets "
        "the same unused `seed`, named in the reply. "
        "Poll GET /pipeline/status."
    ),
    responses={
        400: {
            "description": "No Documents with a PDF, invalid Prompt Set, unknown Chunk version, "
            "a `prompt_numbers` Property that is not in the request, or `ask_again` with a `seed` "
            "that a stored Finding the runs may reuse has."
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


@router.post(
    "/pipeline/affected-runs",
    summary="Which older runs `overwrite_findings` would change",
    description=(
        "Starts nothing. Names the stored Analysis Runs that share a Finding which the pipeline, "
        "given this same body with `overwrite_findings`, would replace. For a Document whose text "
        "is extracted first, the runs on any of its earlier texts count, since the new text may "
        "equal one of them. With `overwrite_index` so do the runs on the text of the present "
        "Chunks, which stay when indexing fails."
    ),
    response_description="`run_ids` and their `count`.",
    responses={
        400: {"description": "As for POST /pipeline."},
        404: {"description": "As for POST /pipeline."},
        502: {"description": "As for POST /pipeline."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def affected_runs(request: Request, payload: PipelineRequest) -> dict[str, Any]:
    with (
        request.app.state.workspace() as workspace,
        upstream("Counting the affected runs", invalid_request=True),
    ):
        pipeline = workspace.pipeline(None)
        pipeline.check(payload)
        dois, _, _ = pipeline.scope(payload)
        affected = pipeline.affected_findings(payload, dois)
    run_ids = sorted({run_id for ref in affected for run_id in ref.run_ids})
    return {"run_ids": run_ids, "count": len(run_ids)}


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
