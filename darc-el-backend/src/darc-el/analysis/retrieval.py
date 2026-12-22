"""Retrieval Method: prompts over the Chunks retrieved for each Property.

The Prompt Set's retrieval queries are embedded and matched against the Document's
Chunks of one Rendition and Chunk version; the best `top_k` Chunks, in reading order and labelled with
their page, go to the model in a single call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from corpus import RenditionStore, SourceText
from indexing import ChunkSet, ChunkStore, ChunkVersion, RenditionIndexService, RetrievedChunk
from vocabulary import Rendition

from .asker import PropertyAsker
from .prompt_sets import PromptSet
from .prompted import MethodResult, answer_to_finding

DEFAULT_TOP_K = 8


def retrieval_settings(
    embedding_model: str, version: ChunkVersion, top_k: int = DEFAULT_TOP_K
) -> str:
    """Everything besides model and Prompt Set that changes what Retrieval finds."""
    return f"top_k={top_k};chunks={version.settings};embedding={embedding_model}"


def passage(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[page {c.page}]\n{c.text}" for c in chunks)


def query_vectors(embedder: Any, prompt_set: PromptSet) -> list[list[float]]:
    """The Prompt Set's retrieval queries, embedded."""
    if not prompt_set.retrieval_queries:
        raise ValueError(f"Prompt Set {prompt_set.property.value} has no retrieval_queries")
    return [embedder.embed_query(query) for query in prompt_set.retrieval_queries]


def rank_chunks(
    chunks: ChunkStore,
    doi: str,
    rendition: Rendition,
    chunk_set: ChunkSet,
    vectors: list[list[float]],
    top_k: int,
) -> list[RetrievedChunk]:
    """The top_k Chunks of the set, best first, each scored by the query it matches best."""
    best: dict[int, RetrievedChunk] = {}
    for vector in vectors:
        for chunk in chunks.search(doi, rendition, chunk_set, vector, top_k):
            if chunk.index not in best or chunk.score > best[chunk.index].score:
                best[chunk.index] = chunk
    return sorted(best.values(), key=lambda c: c.score, reverse=True)[:top_k]


class RetrievalMethod:
    def __init__(
        self,
        asker: PropertyAsker,
        embedder: Any,
        chunks: ChunkStore,
        renditions: RenditionStore,
        version: ChunkVersion,
        indexer: RenditionIndexService | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.asker = asker
        self.embedder = embedder  # EmbeddingService or anything with embed_query() and model_name
        self.chunks = chunks
        self.renditions = renditions
        self.chunk_set = ChunkSet(version=version, embedding_model=embedder.model_name)
        self.indexer = indexer
        self.top_k = top_k

    def source_text(self, doi: str, rendition: Rendition) -> SourceText:
        """The text the Chunks that `find` searches were cut from: an older one than the
        Rendition's when they are Stale. Creates a missing Chunk set first; FileNotFoundError
        when that fails."""
        self._ensure_indexed(doi, rendition)
        return self.chunks.source_text(doi, rendition, self.chunk_set)

    def retrieve(
        self, doi: str, rendition: Rendition, prompt_set: PromptSet
    ) -> list[RetrievedChunk]:
        self._ensure_indexed(doi, rendition)
        vectors = query_vectors(self.embedder, prompt_set)
        top = rank_chunks(self.chunks, doi, rendition, self.chunk_set, vectors, self.top_k)
        return sorted(top, key=lambda c: c.index)  # reading order

    def _ensure_indexed(self, doi: str, rendition: Rendition) -> None:
        """Create a missing Chunk set. An existing one is used as it is, also a Stale one."""
        if self.chunks.count(doi, rendition, self.chunk_set):
            return
        if self.indexer is None:
            raise FileNotFoundError(f"{doi} has no {rendition.value} Chunks: index it first")
        outcome = self.indexer.index(doi, rendition)
        if outcome.status == "failed":
            raise FileNotFoundError(outcome.error or f"indexing {doi} failed")

    def find(self, doi: str, rendition: Rendition, prompt_set: PromptSet, **_: Any) -> MethodResult:
        retrieved = self.retrieve(doi, rendition, prompt_set)
        if not retrieved:
            raise FileNotFoundError(f"{doi} has no {rendition.value} Chunks to search")
        answer = self.asker.ask(prompt_set, passage(retrieved))
        finding = answer_to_finding(
            doi, prompt_set.property, answer, [(c.page, c.text) for c in retrieved]
        )
        path = self.renditions.available(rendition).get(doi)
        return MethodResult(
            finding=finding,
            file_name=(Path(path).stem if path else doi.replace("/", "_", 1)) + ".pdf",
            calls=1,
            retrieved=retrieved,
        )
