"""Build the Analysis Method a run or Prompt Trial asks for."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from corpus import RenditionStore, SourceText
from indexing import ChunkSet, ChunkStore, ChunkVersion, ChunkVersions, RenditionIndexService
from infra.errors import NotConfigured
from vocabulary import AnalysisMethod, Rendition

from .asker import PropertyAsker
from .prompted import PromptedMethod
from .retrieval import DEFAULT_TOP_K, RetrievalMethod, RetrievalSettings

PROMPTED_SETTINGS = "pages;back_matter_cut"


@dataclass(frozen=True)
class TextChanges:
    """What is done before a run that can change the text it asks about: the Documents whose
    Rendition is extracted, and whether existing Chunks are cut again."""

    extracted: Collection[str] = ()
    reindexed: bool = False


NO_CHANGES = TextChanges()


class MethodBuilder:
    """Everywhere, `chunking` names the Chunk version Retrieval uses (None: the default),
    and `keyword_search` says whether it also ranks by keyword. The Prompted Method ignores both,
    whatever they say."""

    def __init__(
        self,
        renditions: RenditionStore,
        embedder: Any | None = None,
        chunks: ChunkStore | None = None,
        versions: ChunkVersions | None = None,
        top_k: int = DEFAULT_TOP_K,
        missing: str | None = None,
    ) -> None:
        """Without an embedder, a chunk store and the Chunk versions only the Prompted Method is
        available; `missing` then says why."""
        self.renditions = renditions
        self.embedder = embedder
        self.chunks = chunks
        self.versions = versions
        self.top_k = top_k
        self.missing = missing

    def check(self, method: AnalysisMethod, chunking: str | None = None) -> None:
        """NotConfigured when the method is not set up, ValueError for an unknown Chunk version."""
        self.version(method, chunking)

    def version(self, method: AnalysisMethod, chunking: str | None = None) -> ChunkVersion | None:
        """The Chunk version the method searches, None for Prompted. Raises as `check`."""
        parts = self._retrieval_parts(method, chunking)
        return None if parts is None else parts[2]

    def _retrieval_parts(
        self, method: AnalysisMethod, chunking: str | None
    ) -> tuple[Any, ChunkStore, ChunkVersion] | None:
        """The embedder, the chunk store and the Chunk version, None for Prompted. Raises as
        `check`."""
        if method is not AnalysisMethod.RETRIEVAL:
            return None
        if self.embedder is None or self.chunks is None or self.versions is None:
            needs = (
                "the retrieval method needs an embedding model, a chunk store and a Chunk version"
            )
            raise NotConfigured(f"{needs}: {self.missing}" if self.missing else needs)
        return self.embedder, self.chunks, self.versions.get(chunking)

    def keyword_search(self, method: AnalysisMethod, asked: bool) -> bool:
        """Whether the method ranks by keyword when `asked` to: never the Prompted Method."""
        return asked and method is AnalysisMethod.RETRIEVAL

    def settings(
        self, method: AnalysisMethod, chunking: str | None = None, keyword_search: bool = False
    ) -> str:
        """Inputs besides model and Prompt Set that change what the method finds."""
        parts = self._retrieval_parts(method, chunking)
        if parts is None:
            return PROMPTED_SETTINGS
        embedder, _, version = parts
        chunk_set = ChunkSet(version=version, embedding_model=embedder.model_name)
        return RetrievalSettings(chunk_set, self.top_k, keyword_search).recorded()

    def known_text(
        self,
        method: AnalysisMethod,
        doi: str,
        rendition: Rendition,
        chunking: str | None = None,
        changes: TextChanges = NO_CHANGES,
    ) -> SourceText | None:
        """The text the method would use after these changes, as its `source_text`, but found
        without indexing anything. FileNotFoundError when there is none. None when it would be a
        newly extracted one."""
        parts = self._retrieval_parts(method, chunking)
        if parts is not None and not changes.reindexed:
            embedder, chunks, version = parts
            chunk_set = ChunkSet(version=version, embedding_model=embedder.model_name)
            if chunks.count(doi, rendition, chunk_set):
                return chunks.source_text(doi, rendition, chunk_set)
        if doi in changes.extracted:
            return None
        return self.renditions.read(doi, rendition).source_text

    def build(
        self,
        method: AnalysisMethod,
        asker: PropertyAsker,
        chunking: str | None = None,
        keyword_search: bool = False,
    ) -> PromptedMethod | RetrievalMethod:
        parts = self._retrieval_parts(method, chunking)
        if parts is None:
            return PromptedMethod(asker, self.renditions)
        embedder, chunks, version = parts
        return RetrievalMethod(
            asker,
            embedder,
            chunks,
            self.renditions,
            version,
            indexer=RenditionIndexService(self.renditions, embedder, chunks, version),
            top_k=self.top_k,
            keyword_search=keyword_search,
        )
