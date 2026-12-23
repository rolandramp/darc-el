"""What the Corpus needs from the slices above it, declared here so it imports neither.

The Workspace passes in Indexing's chunk store as the `ChunkRecords`, and Text Extraction's
outcomes as the `TextExtractionOutcomes`. Both match these by shape alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from vocabulary import Rendition


class IndexingRecord(Protocol):
    """The last Indexing outcome of one Chunk set of a Document's Rendition."""

    @property
    def status(self) -> str:
        """`indexed` or `failed`."""
        ...

    @property
    def chunk_count(self) -> int: ...

    @property
    def indexed_at(self) -> str | None: ...

    @property
    def source_hash(self) -> str | None:
        """Fingerprint of the Markdown Rendition the Chunks were cut from."""
        ...

    @property
    def error(self) -> str | None: ...

    @property
    def chunk_version(self) -> str | None:
        """The Chunk version's name at the last Indexing."""
        ...

    @property
    def chunk_values(self) -> Mapping[str, Any] | None:
        """The Chunk version's effective values."""
        ...

    @property
    def embedding_model(self) -> str | None: ...


class ChunkRecords(Protocol):
    """The Chunks of every Document, as far as the Corpus is concerned."""

    def index_states(self) -> Mapping[tuple[str, Rendition, str], IndexingRecord]:
        """(DOI, Rendition, Chunk set id) -> its last Indexing outcome."""
        ...

    def delete_document(self, doi: str) -> int:
        """Remove every Chunk and Indexing outcome of the Document; return the Chunks removed."""
        ...


class TextExtractionOutcome(Protocol):
    """The last Text Extraction attempt for one PDF and Text Extraction Method."""

    @property
    def status(self) -> str:
        """`written`, `skipped` or `failed`."""
        ...

    @property
    def error(self) -> str | None: ...


class TextExtractionOutcomes(Protocol):
    """The Text Extraction Outcomes that the Corpus reads and forgets."""

    def last(self) -> Mapping[tuple[str, str], TextExtractionOutcome]:
        """(PDF file name, Text Extraction Method value) -> the last outcome."""
        ...

    def forget(self, source: str) -> None:
        """Forget every outcome for the PDF named `source`."""
        ...


__all__ = [
    "ChunkRecords",
    "IndexingRecord",
    "TextExtractionOutcome",
    "TextExtractionOutcomes",
]
