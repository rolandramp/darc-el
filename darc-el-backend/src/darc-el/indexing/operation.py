"""Indexing as a Background Operation.

`start(request)` returns the setup step. Given a Workspace, the setup builds the indexer (which
needs the embedding model and the chunk store), then returns the launch description: the work,
its first status fields, the start message and the reply. The work reports through the
operation interface, so the server's runner, the CLI's printing operation and a test's
recording fake all run it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from infra.background_operations import Launch, OperationInterface
from infra.errors import upstream
from pydantic import BaseModel, Field
from vocabulary import Rendition

from .indexer import IndexOutcome, RenditionIndexService
from .versions import CHUNKING_FIELD

KIND = "indexing"


class RenditionIndexRequest(BaseModel):
    rendition: Rendition = Rendition.OCR
    dois: list[str] | None = Field(
        default=None, description="Documents to index; empty = every Document with this Rendition."
    )
    overwrite: bool = Field(default=False, description="Re-cut and re-embed indexed Documents.")
    chunking: str | None = Field(default=None, description=CHUNKING_FIELD)


class IndexingWorkspace(Protocol):
    """What Indexing needs from the Workspace."""

    def indexer(self, chunking: str | None = None) -> RenditionIndexService:
        """The indexer of the named Chunk version (default: the file's default); ValueError for
        an unknown name, NotConfigured without an embedding model or a chunk store."""
        ...


def start(request: RenditionIndexRequest) -> Callable[[IndexingWorkspace], Launch]:
    """The setup step of Indexing for `request`.

    The setup raises ValueError for an unknown Chunk version, NotConfigured when the embedding model or the chunk store is not set up,
    and Unavailable when building the indexer fails otherwise.
    """

    def setup(workspace: IndexingWorkspace) -> Launch:
        with upstream("Indexing setup", invalid_request=True):
            indexer = workspace.indexer(request.chunking)

        def work(operation: OperationInterface) -> dict[str, Any]:
            def on_progress(outcome: IndexOutcome, done: int, total: int) -> None:
                operation.progress(
                    outcome.model_dump(mode="json"), done=done, total=total, current=outcome.doi
                )

            outcomes = indexer.index_many(
                request.rendition, request.dois, request.overwrite, on_progress
            )
            counts = {status: 0 for status in ("indexed", "skipped", "failed")}
            for outcome in outcomes:
                counts[outcome.status] += 1
            return {
                "summary": counts,
                "message": (
                    f"{request.rendition.value}: {counts['indexed']} indexed, "
                    f"{counts['skipped']} skipped, {counts['failed']} failed."
                ),
            }

        return Launch(
            work,
            fields={
                "rendition": request.rendition.value,
                "dois": list(request.dois or []),
                "overwrite": request.overwrite,
                "chunk_version": indexer.version.name,
                "done": 0,
                "total": None,
                "recent": [],
                "summary": None,
            },
            message="Indexing started.",
            reply={
                "status": "started",
                "rendition": request.rendition.value,
                "dois": request.dois,
                "overwrite": request.overwrite,
                "chunk_version": indexer.version.name,
            },
        )

    return setup
