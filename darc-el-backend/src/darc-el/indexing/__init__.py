"""Indexing: cutting Markdown Renditions into Chunks and embedding them (GLOSSARY.md).

Chunk cutting, the embedding model, the indexer, and the chunk store (its interface, its Neo4j
implementation and its in-memory implementation). The chunk store is also the Corpus's
`ChunkRecords`. `start(request)` is its Background Operation; its HTTP routes are in
`indexing.routes`. Renditions are read only through the Corpus.
"""

from __future__ import annotations

from .chunks import CHUNK_OVERLAP, CHUNK_SIZE, chunk_text
from .embedding import EmbeddingService
from .indexer import IndexOutcome, RenditionIndexService, chunk_document
from .neo4j_store import Neo4jChunkStore, vector_index_statement
from .operation import KIND, IndexingWorkspace, RenditionIndexRequest, start
from .store import ChunkStore, IndexRecord, InMemoryChunkStore, RenditionChunk, RetrievedChunk

__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "KIND",
    "ChunkStore",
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
    "start",
    "vector_index_statement",
]
