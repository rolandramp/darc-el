"""Retrieval Method: prompts over the Chunks retrieved for each Property.

The Prompt Set's retrieval queries are embedded and matched against the Document's
Chunks of one Rendition; the best `top_k` Chunks, in reading order and labelled with
their page, go to the model in a single call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.property_analysis import Rendition
from service.chunk_store import ChunkStore, RetrievedChunk
from service.prompt_set_service import PromptSet
from service.prompted_method import MethodResult, answer_to_finding
from service.property_asker import PropertyAsker
from service.rendition_index_service import RenditionIndexService
from service.rendition_store import RenditionStore

DEFAULT_TOP_K = 8


def retrieval_settings(embedding_model: str, top_k: int = DEFAULT_TOP_K) -> str:
    """Everything besides model and Prompt Set that changes what Retrieval finds."""
    from service.document_service import CHUNK_OVERLAP, CHUNK_SIZE

    return f"top_k={top_k};chunks={CHUNK_SIZE}/{CHUNK_OVERLAP};embedding={embedding_model}"


def passage(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[page {c.page}]\n{c.text}" for c in chunks)


class RetrievalMethod:
    def __init__(
        self,
        asker: PropertyAsker,
        embedder: Any,
        chunks: ChunkStore,
        renditions: RenditionStore,
        indexer: RenditionIndexService | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.asker = asker
        self.embedder = embedder  # EmbeddingService or anything with embed_query()
        self.chunks = chunks
        self.renditions = renditions
        self.indexer = indexer
        self.top_k = top_k

    def retrieve(
        self, doi: str, rendition: Rendition, prompt_set: PromptSet
    ) -> list[RetrievedChunk]:
        if not prompt_set.retrieval_queries:
            raise ValueError(f"Prompt Set {prompt_set.property.value} has no retrieval_queries")
        self._ensure_indexed(doi, rendition)
        best: dict[int, RetrievedChunk] = {}
        for query in prompt_set.retrieval_queries:
            vector = self.embedder.embed_query(query)
            for chunk in self.chunks.search(doi, rendition, vector, self.top_k):
                if chunk.index not in best or chunk.score > best[chunk.index].score:
                    best[chunk.index] = chunk
        top = sorted(best.values(), key=lambda c: c.score, reverse=True)[: self.top_k]
        return sorted(top, key=lambda c: c.index)  # reading order

    def _ensure_indexed(self, doi: str, rendition: Rendition) -> None:
        if self.chunks.count(doi, rendition):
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
