"""Chunks cut from Markdown Renditions, and searching them within one Document."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from vocabulary import Rendition


class RenditionChunk(BaseModel):
    doi: str
    rendition: Rendition
    index: int = Field(description="Position in the Document, counted over all pages.")
    page: int
    text: str
    embedding: list[float] | None = None


class IndexRecord(BaseModel):
    """The last Indexing outcome of one Document's Rendition."""

    status: Literal["indexed", "failed"]
    chunk_count: int = 0
    indexed_at: str | None = Field(default=None, description="When it was last indexed.")
    source_hash: str | None = Field(
        default=None, description="Fingerprint of the Markdown Rendition the Chunks were cut from."
    )
    error: str | None = None


class RetrievedChunk(BaseModel):
    index: int
    page: int
    text: str
    score: float


class ChunkStore(Protocol):
    def count(self, doi: str, rendition: Rendition) -> int:
        """Number of embedded Chunks of the Document for this Rendition."""

    def replace(
        self, doi: str, file_name: str, rendition: Rendition, chunks: list[RenditionChunk]
    ) -> None:
        """Replace the Document's Chunks for this Rendition."""

    def search(
        self, doi: str, rendition: Rendition, vector: list[float], top_k: int
    ) -> list[RetrievedChunk]:
        """The top_k Chunks of this Document and Rendition closest to `vector` (cosine)."""

    def record_index(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        status: Literal["indexed", "failed"],
        chunk_count: int = 0,
        source_hash: str | None = None,
        error: str | None = None,
    ) -> None:
        """Remember the outcome of Indexing this Document's Rendition."""

    def index_states(self) -> dict[tuple[str, Rendition], IndexRecord]:
        """Per (DOI, Rendition): embedded Chunk count and last Indexing outcome.

        Documents with Chunks but no recorded outcome (indexed before outcomes were
        kept) are included as `indexed` without date or fingerprint.
        """

    def delete_document(self, doi: str) -> int:
        """Remove every Chunk and Indexing outcome of the Document, and the Document itself
        unless Findings remain; return the Chunks removed."""


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class InMemoryChunkStore:
    def __init__(self) -> None:
        self.chunks: dict[tuple[str, Rendition], list[RenditionChunk]] = {}
        self.records: dict[tuple[str, Rendition], IndexRecord] = {}

    def count(self, doi: str, rendition: Rendition) -> int:
        return sum(1 for c in self.chunks.get((doi, rendition), []) if c.embedding is not None)

    def replace(
        self, doi: str, file_name: str, rendition: Rendition, chunks: list[RenditionChunk]
    ) -> None:
        self.chunks[(doi, rendition)] = list(chunks)

    def search(
        self, doi: str, rendition: Rendition, vector: list[float], top_k: int
    ) -> list[RetrievedChunk]:
        scored = [
            RetrievedChunk(
                index=c.index, page=c.page, text=c.text, score=cosine(c.embedding, vector)
            )
            for c in self.chunks.get((doi, rendition), [])
            if c.embedding is not None
        ]
        return sorted(scored, key=lambda c: c.score, reverse=True)[:top_k]

    def record_index(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        status: Literal["indexed", "failed"],
        chunk_count: int = 0,
        source_hash: str | None = None,
        error: str | None = None,
    ) -> None:
        previous = self.records.get((doi, rendition))
        if status == "failed" and previous is not None:
            # Keep when and from what the surviving Chunks were indexed.
            self.records[(doi, rendition)] = previous.model_copy(
                update={"status": "failed", "error": error}
            )
            return
        self.records[(doi, rendition)] = IndexRecord(
            status=status,
            chunk_count=chunk_count,
            indexed_at=datetime.now(timezone.utc).isoformat() if status == "indexed" else None,
            source_hash=source_hash,
            error=error,
        )

    def index_states(self) -> dict[tuple[str, Rendition], IndexRecord]:
        states: dict[tuple[str, Rendition], IndexRecord] = {}
        for key in set(self.chunks) | set(self.records):
            count = self.count(*key)
            record = self.records.get(key)
            if record is None:
                if count:
                    states[key] = IndexRecord(status="indexed", chunk_count=count)
                continue
            states[key] = record.model_copy(update={"chunk_count": count})
        return states

    def delete_document(self, doi: str) -> int:
        removed = 0
        for key in [k for k in self.chunks if k[0] == doi]:
            removed += len(self.chunks.pop(key))
        for key in [k for k in self.records if k[0] == doi]:
            del self.records[key]
        return removed
