"""Cut a Markdown Rendition into Chunks, embed them and store them for the Retrieval Method.

Chunks are cut from the same text the Prompted Method reads (back matter removed), and
never cross a page, so every retrieved Chunk has an exact page (docs/adr/0001).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from core.doi import normalize_doi
from core.property_analysis import Rendition
from pydantic import BaseModel
from service.chunk_store import ChunkStore, RenditionChunk
from service.document_service import chunk_text
from service.rendition_store import RenditionDocument, RenditionStore


class IndexOutcome(BaseModel):
    doi: str
    rendition: Rendition
    status: Literal["indexed", "skipped", "failed"]
    chunk_count: int = 0
    error: str | None = None
    duration_s: float = 0.0


def chunk_document(document: RenditionDocument) -> list[RenditionChunk]:
    chunks: list[RenditionChunk] = []
    for page in document.pages:
        for piece in chunk_text(page.text):
            chunks.append(
                RenditionChunk(
                    doi=document.doi,
                    rendition=document.rendition,
                    index=len(chunks),
                    page=page.number,
                    text=piece,
                )
            )
    return chunks


class RenditionIndexService:
    def __init__(self, renditions: RenditionStore, embedder: Any, chunks: ChunkStore) -> None:
        self.renditions = renditions
        self.embedder = embedder  # EmbeddingService or anything with embed_documents()
        self.chunks = chunks

    def index(self, doi: str, rendition: Rendition, overwrite: bool = False) -> IndexOutcome:
        doi = normalize_doi(doi)
        started = time.monotonic()
        if not overwrite:
            existing = self.chunks.count(doi, rendition)
            if existing:
                return IndexOutcome(
                    doi=doi, rendition=rendition, status="skipped", chunk_count=existing
                )
        try:
            document = self.renditions.read(doi, rendition)
        except FileNotFoundError as exc:
            return IndexOutcome(doi=doi, rendition=rendition, status="failed", error=str(exc))
        chunks = chunk_document(document)
        try:
            vectors = self.embedder.embed_documents([c.text for c in chunks]) if chunks else []
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk.embedding = vector
            self.chunks.replace(doi, Path(document.path).stem + ".pdf", rendition, chunks)
        except Exception as exc:  # embedding server or Neo4j unavailable
            return IndexOutcome(
                doi=doi,
                rendition=rendition,
                status="failed",
                error=f"indexing failed: {exc}",
                duration_s=round(time.monotonic() - started, 2),
            )
        return IndexOutcome(
            doi=doi,
            rendition=rendition,
            status="indexed",
            chunk_count=len(chunks),
            duration_s=round(time.monotonic() - started, 2),
        )

    def index_many(
        self,
        rendition: Rendition,
        dois: list[str] | None = None,
        overwrite: bool = False,
        on_progress: Callable[[IndexOutcome, int, int], None] | None = None,
    ) -> list[IndexOutcome]:
        """Index the given Documents, or every Document that has this Rendition."""
        targets = (
            [normalize_doi(d) for d in dois]
            if dois
            else sorted(self.renditions.available(rendition))
        )
        outcomes: list[IndexOutcome] = []
        for doi in targets:
            outcome = self.index(doi, rendition, overwrite)
            outcomes.append(outcome)
            if on_progress:
                on_progress(outcome, len(outcomes), len(targets))
        return outcomes
