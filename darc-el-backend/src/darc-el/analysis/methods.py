"""Build the Analysis Method a run or Prompt Trial asks for."""

from __future__ import annotations

from typing import Any

from corpus import RenditionStore
from indexing import ChunkStore, ChunkVersion, RenditionIndexService
from infra.errors import NotConfigured
from vocabulary import AnalysisMethod

from .asker import PropertyAsker
from .prompted import PromptedMethod
from .retrieval import DEFAULT_TOP_K, RetrievalMethod, retrieval_settings

PROMPTED_SETTINGS = "pages;back_matter_cut"


class MethodBuilder:
    def __init__(
        self,
        renditions: RenditionStore,
        embedder: Any | None = None,
        chunks: ChunkStore | None = None,
        version: ChunkVersion | None = None,
        top_k: int = DEFAULT_TOP_K,
        missing: str | None = None,
    ) -> None:
        """Without an embedder, a chunk store and a Chunk version only the Prompted Method is
        available; `missing` then says why."""
        self.renditions = renditions
        self.embedder = embedder
        self.chunks = chunks
        self.version = version
        self.top_k = top_k
        self.missing = missing

    def check(self, method: AnalysisMethod) -> None:
        inputs = (self.embedder, self.chunks, self.version)
        if method is AnalysisMethod.RETRIEVAL and any(given is None for given in inputs):
            needs = (
                "the retrieval method needs an embedding model, a chunk store and a Chunk version"
            )
            raise NotConfigured(f"{needs}: {self.missing}" if self.missing else needs)

    def settings(self, method: AnalysisMethod) -> str:
        """Inputs besides model and Prompt Set that change what the method finds."""
        if method is AnalysisMethod.RETRIEVAL:
            self.check(method)
            embedding_model = getattr(self.embedder, "model_name", "?")
            return retrieval_settings(embedding_model, self.version, self.top_k)
        return PROMPTED_SETTINGS

    def indexer(self) -> RenditionIndexService:
        self.check(AnalysisMethod.RETRIEVAL)
        return RenditionIndexService(self.renditions, self.embedder, self.chunks, self.version)

    def build(
        self, method: AnalysisMethod, asker: PropertyAsker
    ) -> PromptedMethod | RetrievalMethod:
        self.check(method)
        if method is AnalysisMethod.RETRIEVAL:
            return RetrievalMethod(
                asker,
                self.embedder,
                self.chunks,
                self.renditions,
                indexer=self.indexer(),
                top_k=self.top_k,
            )
        return PromptedMethod(asker, self.renditions)
