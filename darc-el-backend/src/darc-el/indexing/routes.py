"""HTTP routes of Indexing: start Indexing a Rendition, read its status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .operation import KIND, RenditionIndexRequest, start

router = APIRouter()


@router.post(
    "/renditions/index",
    status_code=202,
    summary="Index Markdown Renditions for the Retrieval Method",
    description=(
        "Starts a background job that cuts each Document's Markdown Rendition into page-bound "
        "Chunks (back matter removed), embeds them and stores them in Neo4j, replacing "
        "the Rendition's earlier Chunks of the same Chunk version and embedding model; others "
        "stay. Already indexed Documents are skipped unless `overwrite` is "
        "true. Analysis Runs with the retrieval method also index missing Documents on their "
        "own. Poll GET /renditions/index/status."
    ),
    response_description="The started job.",
    responses={
        409: {
            "description": "Text Extraction, Indexing, a pipeline or an Analysis Run is running."
        },
        502: {"description": "The embedding model or Neo4j is not configured."},
    },
)
async def index_renditions(request: Request, payload: RenditionIndexRequest) -> dict[str, Any]:
    state = request.app.state
    return await state.operations.launch(KIND, state.workspace, start(payload))


@router.get(
    "/renditions/index/status",
    summary="Get Indexing status",
    description="Progress of the current or last Indexing job.",
)
def index_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))
