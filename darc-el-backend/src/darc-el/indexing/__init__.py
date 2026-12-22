"""Indexing: cutting Markdown Renditions into Chunks and embedding them (GLOSSARY.md).

Chunk cutting, the embedding model, the indexer, and the chunk store (its interface, its Neo4j
implementation and its in-memory implementation). The chunk store is also the Corpus's
`ChunkRecords`. `start(request)` is its Background Operation; its HTTP routes are in
`indexing.routes`. Renditions are read only through the Corpus.
"""

from __future__ import annotations

from .chunks import CUTTERS, chunk_text
from .embedding import EmbeddingService
from .indexer import IndexOutcome, RenditionIndexService, chunk_document, cut_page
from .neo4j_store import Neo4jChunkStore
from .operation import KIND, IndexingWorkspace, RenditionIndexRequest, start
from .store import ChunkStore, IndexRecord, InMemoryChunkStore, RenditionChunk, RetrievedChunk
from .versions import (
    CHUNKING_FIELD,
    ChunkSet,
    ChunkVersion,
    ChunkVersions,
    load_chunk_versions,
    resolve_chunk_versions_path,
)

__all__ = [
    "CHUNKING_FIELD",
    "CUTTERS",
    "KIND",
    "ChunkSet",
    "ChunkStore",
    "ChunkVersion",
    "ChunkVersions",
    "EmbeddingService",
    "InMemoryChunkStore",
    "IndexOutcome",
    "IndexRecord",
    "IndexingWorkspace",
    "Neo4jChunkStore",
    "RenditionChunk",
    "RenditionIndexRequest",
    "RenditionIndexService",
    "RetrievedChunk",
    "chunk_document",
    "chunk_text",
    "cut_page",
    "load_chunk_versions",
    "resolve_chunk_versions_path",
    "start",
]
