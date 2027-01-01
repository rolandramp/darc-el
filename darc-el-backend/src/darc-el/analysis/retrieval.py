"""Retrieval Method: prompts over the Chunks retrieved for each Property.

The Prompt Set's retrieval queries are embedded and matched against the Document's
Chunks of one Rendition and Chunk version, on request also by keyword; the best `top_k` Chunks,
in reading order and labelled with their page, go to the model in a single call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corpus import RenditionStore, SourceText
from indexing import ChunkSet, ChunkStore, ChunkVersion, RenditionIndexService, RetrievedChunk
from infra import tracing
from vocabulary import Rendition

from .asker import PropertyAsker
from .prompt_sets import PromptSet
from .prompted import MethodResult, answer_to_finding
from .retrieval_options import KEYWORD_REVISION, with_keywords

DEFAULT_TOP_K = 8


@dataclass(frozen=True)
class RetrievalSettings:
    """How the Retrieval Method searches: everything besides model and Prompt Set that changes what
    it finds."""

    chunk_set: ChunkSet
    top_k: int = DEFAULT_TOP_K
    keyword_search: bool = False

    def recorded(self) -> str:
        """The settings as runs and Findings record them, which decides what is reused. Keyword
        search adds to it only when it is on, so that Findings made without it stay reusable."""
        version, model = self.chunk_set.version, self.chunk_set.embedding_model
        settings = f"top_k={self.top_k};chunks={version.settings};embedding={model}"
        if self.keyword_search:
            settings += f";keyword_search=on;keyword_search_revision={KEYWORD_REVISION}"
        return settings

    def tags(self) -> list[str]:
        """The settings as a Trace's tags."""
        return [
            f"chunks:{self.chunk_set.version.name}",
            f"top_k:{self.top_k}",
            f"keywords:{'on' if self.keyword_search else 'off'}",
        ]

    def metadata(self) -> dict[str, object]:
        """The settings as a Trace's metadata, one key each: together they can pass the 200
        characters Langfuse keeps of a value. `top_k` alone is the chat model's sampling
        parameter."""
        return {
            "chunk_version": self.chunk_set.version.name,
            "chunk_settings": self.chunk_set.version.settings,
            "retrieval_top_k": self.top_k,
            "keyword_search": self.keyword_search,
            "embedding_model": self.chunk_set.embedding_model,
        }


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
        keyword_search: bool = False,
    ) -> None:
        self.asker = asker
        self.embedder = embedder  # EmbeddingService or anything with embed_query() and model_name
        self.chunks = chunks
        self.renditions = renditions
        self.indexer = indexer
        self.retrieval = RetrievalSettings(
            ChunkSet(version=version, embedding_model=embedder.model_name), top_k, keyword_search
        )

    def source_text(self, doi: str, rendition: Rendition) -> SourceText:
        """The text the Chunks that `find` searches were cut from: an older one than the
        Rendition's when they are Stale. Creates a missing Chunk set first; FileNotFoundError
        when that fails or gives no Chunks."""
        self._ensure_indexed(doi, rendition)
        return self.chunks.source_text(doi, rendition, self.retrieval.chunk_set)

    def retrieve(
        self, doi: str, rendition: Rendition, prompt_set: PromptSet
    ) -> list[RetrievedChunk]:
        """The Chunks to show the model, in reading order; the search is a step of the Trace now
        open, if any. Creates a missing Chunk set first."""
        count = self._ensure_indexed(doi, rendition)
        settings = self.retrieval
        with tracing.trace_step(
            "retrieval",
            "retriever",
            input=prompt_set.retrieval_queries,
            metadata={**settings.metadata(), "chunks_ranked": count},
        ) as step:
            vectors = query_vectors(self.embedder, prompt_set)
            # Keyword search ranks every Chunk again, not only the closest ones.
            limit = count if settings.keyword_search else settings.top_k
            ranked = rank_chunks(self.chunks, doi, rendition, settings.chunk_set, vectors, limit)
            if settings.keyword_search:
                ranked = with_keywords(ranked, prompt_set.retrieval_queries)
            sent = ranked[: settings.top_k]
            # `score` is the vector score. With keyword search the order is that of the fused
            # ranking, so a Chunk can rank above one with a higher score.
            step.set_output(
                [{"rank": rank, **chunk.model_dump()} for rank, chunk in enumerate(sent, 1)]
            )
        return sorted(sent, key=lambda c: c.index)  # reading order

    def _ensure_indexed(self, doi: str, rendition: Rendition) -> int:
        """Create a missing Chunk set. An existing one is used as it is, also a Stale one. Gives
        the number of Chunks in it."""
        if count := self.chunks.count(doi, rendition, self.retrieval.chunk_set):
            return count
        if self.indexer is None:
            raise FileNotFoundError(f"{doi} has no {rendition.value} Chunks: index it first")
        outcome = self.indexer.index(doi, rendition)
        if outcome.status == "failed":
            raise FileNotFoundError(outcome.error or f"indexing {doi} failed")
        if not outcome.chunk_count:  # a Rendition without text
            raise FileNotFoundError(f"{doi} has no {rendition.value} Chunks to search")
        return outcome.chunk_count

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
