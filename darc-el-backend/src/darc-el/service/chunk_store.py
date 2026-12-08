"""Chunks cut from Markdown Renditions, and searching them within one Document."""

from __future__ import annotations

import math
from typing import Protocol

from core.property_analysis import Rendition
from pydantic import BaseModel, Field


class RenditionChunk(BaseModel):
    doi: str
    rendition: Rendition
    index: int = Field(description="Position in the Document, counted over all pages.")
    page: int
    text: str
    embedding: list[float] | None = None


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


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class InMemoryChunkStore:
    def __init__(self) -> None:
        self.chunks: dict[tuple[str, Rendition], list[RenditionChunk]] = {}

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
