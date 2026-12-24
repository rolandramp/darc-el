"""Cut a Markdown Rendition into Chunks, embed them and store them for the Retrieval Method.

Chunks are cut from the same text the Prompted Method reads (back matter removed), less what the
version's cleanup removes, and never cross a page, so every retrieved Chunk has an exact page.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from corpus import RenditionDocument, RenditionStore, fingerprint
from infra.doi import normalize_doi
from pydantic import BaseModel
from vocabulary import Rendition

from .chunks import CUTTERS, Piece
from .cleanup import clean_pages
from .context import Context
from .store import ChunkStore, RenditionChunk
from .versions import ChunkSet, ChunkVersion


class IndexOutcome(BaseModel):
    doi: str
    rendition: Rendition
    status: Literal["indexed", "skipped", "failed"]
    chunk_count: int = 0
    error: str | None = None
    duration_s: float = 0.0


def cut_page(text: str, version: ChunkVersion) -> list[str]:
    """The Chunk texts of one page."""
    return [piece.text for piece in _cut(text, version)]


def _cut(text: str, version: ChunkVersion) -> list[Piece]:
    return CUTTERS[version.cutter].cut(text, version.size, version.overlap)


def chunk_document(
    document: RenditionDocument, version: ChunkVersion
) -> tuple[list[RenditionChunk], list[str]]:
    """The Chunks to store, and for each the text to embed: its own, after its context when the
    version has it."""
    pages = document.pages
    if version.cleanup:
        pages = clean_pages(pages, references_cut=document.back_matter_from is not None)
    context = Context(document) if version.context else None
    chunks: list[RenditionChunk] = []
    embedded: list[str] = []
    for page in pages:
        if context:
            context.next_page(page.text)
        for start, text in _cut(page.text, version):
            before = context.for_chunk_at(start) if context else ""
            embedded.append(f"{before}\n\n{text}" if before else text)
            chunks.append(
                RenditionChunk(
                    doi=document.doi,
                    rendition=document.rendition,
                    index=len(chunks),
                    page=page.number,
                    text=text,
                )
            )
    return chunks, embedded


class RenditionIndexService:
    """Indexes one Chunk version with one embedding model; other Chunk sets are left alone."""

    def __init__(
        self,
        renditions: RenditionStore,
        embedder: Any,
        chunks: ChunkStore,
        version: ChunkVersion,
    ) -> None:
        self.renditions = renditions
        self.embedder = (
            embedder  # EmbeddingService or anything with embed_documents() and model_name
        )
        self.chunks = chunks
        self.version = version
        self.chunk_set = ChunkSet(version=version, embedding_model=embedder.model_name)

    def index(self, doi: str, rendition: Rendition, overwrite: bool = False) -> IndexOutcome:
        doi = normalize_doi(doi)
        started = time.monotonic()
        if not overwrite:
            existing = self.chunks.count(doi, rendition, self.chunk_set)
            if existing:
                return IndexOutcome(
                    doi=doi, rendition=rendition, status="skipped", chunk_count=existing
                )
        try:
            document = self.renditions.read(doi, rendition)
        except (FileNotFoundError, UnicodeDecodeError) as exc:
            return IndexOutcome(doi=doi, rendition=rendition, status="failed", error=str(exc))
        file_name = Path(document.path).stem + ".pdf"
        try:
            # Fingerprint before cutting: a Rendition rewritten meanwhile then shows as Stale.
            source_hash = fingerprint(Path(document.path))
            chunks, embedded = chunk_document(document, self.version)
            vectors = self.embedder.embed_documents(embedded) if chunks else []
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk.embedding = vector
            self.chunks.replace(
                doi, file_name, rendition, self.chunk_set, chunks, document.source_text
            )
        except (
            Exception
        ) as exc:  # embedding server or Neo4j unavailable, or a text that cannot be cut
            error = f"indexing failed: {exc}"
            self._record(doi, file_name, rendition, "failed", error=error)
            return IndexOutcome(
                doi=doi,
                rendition=rendition,
                status="failed",
                error=error,
                duration_s=round(time.monotonic() - started, 2),
            )
        self._record(
            doi, file_name, rendition, "indexed", chunk_count=len(chunks), source_hash=source_hash
        )
        return IndexOutcome(
            doi=doi,
            rendition=rendition,
            status="indexed",
            chunk_count=len(chunks),
            duration_s=round(time.monotonic() - started, 2),
        )

    def _record(self, doi: str, file_name: str, rendition: Rendition, status, **details) -> None:
        # Losing the bookkeeping must not turn a finished Indexing into a failure.
        try:
            self.chunks.record_index(doi, file_name, rendition, self.chunk_set, status, **details)
        except Exception:  # pragma: no cover - Neo4j went away between the two writes
            pass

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
