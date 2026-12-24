"""HTTP routes of Indexing: list the Chunk versions, start Indexing a Rendition, read its status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from infra.errors import NotConfigured

from .operation import KIND, RenditionIndexRequest, start
from .versions import ChunkSet

router = APIRouter()


@router.get(
    "/chunk-versions",
    summary="List the Chunk versions",
    description=(
        "The versions declared in config/chunking.yaml with their values, in the file's order, "
        "and the name of the default. `chunk_set` is the id under which GET /documents lists the "
        "version's Chunks for the current embedding model; without one it is null and "
        "`embedding_error` says why."
    ),
    responses={502: {"description": "The Chunk versions file is missing or invalid."}},
)
def list_chunk_versions(request: Request) -> dict[str, Any]:
    embedding_model, embedding_error = None, None
    with request.app.state.workspace() as workspace:
        try:
            versions = workspace.chunk_versions
        except ValueError as exc:
            raise NotConfigured(str(exc)) from exc
        try:
            embedding_model = workspace.models.embedder().model_name
        except ValueError as exc:
            embedding_error = str(exc)
    return {
        "default": versions.default,
        "embedding_model": embedding_model,
        "embedding_error": embedding_error,
        "versions": [
            version.model_dump()
            | {
                "chunk_set": ChunkSet(version=version, embedding_model=embedding_model).id
                if embedding_model
                else None
            }
            for version in versions.versions.values()
        ],
    }


@router.post(
    "/renditions/index",
    status_code=202,
    summary="Index Markdown Renditions for the Retrieval Method",
    description=(
        "Starts a Background Operation that cuts each Document's Markdown Rendition into page-bound "
        "Chunks (back matter removed), embeds them and stores them in Neo4j, replacing "
        "the Rendition's earlier Chunks of the same Chunk version and embedding model; others "
        "stay. `chunking` names the Chunk version. Already indexed Documents are skipped unless `overwrite` is "
        "true. Analysis Runs with the retrieval method also index missing Documents on their "
        "own. Poll GET /renditions/index/status."
    ),
    response_description="The started Background Operation.",
    responses={
        400: {"description": "Unknown Chunk version."},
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
    description="Progress of the current or last Indexing.",
)
def index_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))
