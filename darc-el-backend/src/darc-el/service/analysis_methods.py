"""Build the Analysis Method a run or Prompt Trial asks for."""

from __future__ import annotations

from typing import Any

from core.errors import NotConfigured
from core.property_analysis import AnalysisMethod
from service.chunk_store import ChunkStore
from service.prompted_method import PromptedMethod
from service.property_asker import PropertyAsker
from service.rendition_index_service import RenditionIndexService
from service.rendition_store import RenditionStore
from service.retrieval_method import DEFAULT_TOP_K, RetrievalMethod, retrieval_settings

PROMPTED_SETTINGS = "pages;back_matter_cut"


class MethodBuilder:
    def __init__(
        self,
        renditions: RenditionStore,
        embedder: Any | None = None,
        chunks: ChunkStore | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        """Without an embedder and a chunk store only the Prompted Method is available."""
        self.renditions = renditions
        self.embedder = embedder
        self.chunks = chunks
        self.top_k = top_k

    def check(self, method: AnalysisMethod) -> None:
        if method is AnalysisMethod.RETRIEVAL and (self.embedder is None or self.chunks is None):
            raise NotConfigured("the retrieval method needs an embedding model and a chunk store")

    def settings(self, method: AnalysisMethod) -> str:
        """Inputs besides model and Prompt Set that change what the method finds."""
        if method is AnalysisMethod.RETRIEVAL:
            return retrieval_settings(getattr(self.embedder, "model_name", "?"), self.top_k)
        return PROMPTED_SETTINGS

    def indexer(self) -> RenditionIndexService:
        self.check(AnalysisMethod.RETRIEVAL)
        return RenditionIndexService(self.renditions, self.embedder, self.chunks)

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
