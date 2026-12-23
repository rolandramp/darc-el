"""Chunks cut from Markdown Renditions, kept side by side per Chunk set, and searching one set
within one Document."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from corpus import SourceText
from pydantic import BaseModel, Field
from vocabulary import Rendition

from .versions import ChunkSet


class RenditionChunk(BaseModel):
    doi: str
    rendition: Rendition
    index: int = Field(description="Position in the Document, counted over all pages.")
    page: int
    text: str
    embedding: list[float] | None = None


class IndexRecord(BaseModel):
    """The last Indexing outcome of one Chunk set of a Document's Rendition."""

    status: Literal["indexed", "failed"]
    chunk_count: int = 0
    indexed_at: str | None = Field(default=None, description="When it was last indexed.")
    source_hash: str | None = Field(
        default=None, description="Fingerprint of the Markdown Rendition the Chunks were cut from."
    )
    error: str | None = None
    chunk_version: str | None = Field(
        default=None, description="The Chunk version's name at that Indexing."
    )
    chunk_values: dict[str, Any] | None = Field(
        default=None, description="The Chunk version's effective values."
    )
    embedding_model: str | None = None


class RetrievedChunk(BaseModel):
    index: int
    page: int
    text: str
    score: float


class ChunkStore(Protocol):
    def count(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> int:
        """Number of embedded Chunks the Document has in this set for this Rendition."""

    def replace(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        chunks: list[RenditionChunk],
        source_text: SourceText,
    ) -> None:
        """Replace the Document's Chunks of this set for this Rendition, and which text they were
        cut from, both or neither; other sets stay."""

    def source_text(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> SourceText:
        """The text this set's Chunks were cut from, also when they are Stale. Without a hash for
        Chunks stored before it was recorded, or when there are none."""

    def search(
        self,
        doi: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        vector: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """The top_k Chunks of this Document, Rendition and set closest to `vector` (cosine)."""

    def record_index(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        status: Literal["indexed", "failed"],
        chunk_count: int = 0,
        source_hash: str | None = None,
        error: str | None = None,
    ) -> None:
        """Remember the outcome of Indexing this set of the Document's Rendition."""

    def index_states(self) -> dict[tuple[str, Rendition, str], IndexRecord]:
        """Per (DOI, Rendition, Chunk set id): embedded Chunk count and last Indexing outcome.

        Chunks whose outcome is not recorded yet (`replace` stores them first) are included as
        `indexed` without date, fingerprint or version.
        """

    def delete_document(self, doi: str) -> int:
        """Remove every Chunk and Indexing outcome of the Document, in every set, and the Document itself
        unless Findings remain; return the Chunks removed."""


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class InMemoryChunkStore:
    def __init__(self) -> None:
        self.chunks: dict[tuple[str, Rendition, str], list[RenditionChunk]] = {}
        self.records: dict[tuple[str, Rendition, str], IndexRecord] = {}
        self.source_texts: dict[tuple[str, Rendition, str], SourceText] = {}

    def count(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> int:
        return self._count((doi, rendition, chunk_set.id))

    def _count(self, key: tuple[str, Rendition, str]) -> int:
        return sum(1 for c in self.chunks.get(key, []) if c.embedding is not None)

    def replace(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        chunks: list[RenditionChunk],
        source_text: SourceText,
    ) -> None:
        key = (doi, rendition, chunk_set.id)
        self.chunks[key] = list(chunks)
        self.source_texts[key] = source_text

    def source_text(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> SourceText:
        return self.source_texts.get((doi, rendition, chunk_set.id)) or SourceText()

    def search(
        self,
        doi: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        vector: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        scored = [
            RetrievedChunk(
                index=c.index, page=c.page, text=c.text, score=cosine(c.embedding, vector)
            )
            for c in self.chunks.get((doi, rendition, chunk_set.id), [])
            if c.embedding is not None
        ]
        return sorted(scored, key=lambda c: c.score, reverse=True)[:top_k]

    def record_index(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        status: Literal["indexed", "failed"],
        chunk_count: int = 0,
        source_hash: str | None = None,
        error: str | None = None,
    ) -> None:
        key = (doi, rendition, chunk_set.id)
        previous = self.records.get(key)
        if status == "failed" and previous is not None:
            # Keep when and from what the surviving Chunks were indexed.
            self.records[key] = previous.model_copy(
                update={
                    "status": "failed",
                    "error": error,
                    "chunk_version": chunk_set.version.name,
                }
            )
            return
        self.records[key] = IndexRecord(
            status=status,
            chunk_count=chunk_count,
            indexed_at=datetime.now(timezone.utc).isoformat() if status == "indexed" else None,
            source_hash=source_hash,
            error=error,
            chunk_version=chunk_set.version.name,
            chunk_values=chunk_set.version.effective_values(),
            embedding_model=chunk_set.embedding_model,
        )

    def index_states(self) -> dict[tuple[str, Rendition, str], IndexRecord]:
        states: dict[tuple[str, Rendition, str], IndexRecord] = {}
        for key in set(self.chunks) | set(self.records):
            count = self._count(key)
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
        for key in [k for k in self.source_texts if k[0] == doi]:
            del self.source_texts[key]
        return removed
