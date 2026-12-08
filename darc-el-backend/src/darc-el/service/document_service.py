"""Text helpers shared by Text Extraction and Indexing, and search over all Chunks."""

from __future__ import annotations

import io
import os
from typing import Any, ClassVar

from pydantic import BaseModel
from service.neo4j_document_service import Neo4jDocumentService

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Overlapping character windows, used to cut Rendition pages into Chunks."""
    normalized = text.strip()
    if not normalized:
        return []
    pieces: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + chunk_size)
        piece = normalized[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return pieces


class DocumentService(BaseModel):
    default_pdf_zlib_max_output_length: ClassVar[int] = 200_000_000
    pdf_zlib_max_output_length_env_name: ClassVar[str] = "PDF_ZLIB_MAX_OUTPUT_LENGTH"

    def search_chunks(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        neo4j_service = Neo4jDocumentService()
        return neo4j_service.search_chunks(query_embedding, top_k)

    def extract_pdf_pages(self, data: bytes) -> tuple[dict[str, Any], list[str]]:
        """Return PDF metadata and the pypdf text of every page, in page order."""
        from pypdf import PdfReader
        from pypdf import filters as pypdf_filters

        configured_limit = self._pdf_zlib_max_output_length()
        if pypdf_filters.ZLIB_MAX_OUTPUT_LENGTH != configured_limit:
            pypdf_filters.ZLIB_MAX_OUTPUT_LENGTH = configured_limit

        reader = PdfReader(io.BytesIO(data))
        page_texts = [page.extract_text() or "" for page in reader.pages]
        metadata = {
            "page_count": len(reader.pages),
            "pdf_metadata": self._stringify_metadata(reader.metadata or {}),
        }
        return metadata, page_texts

    def _pdf_zlib_max_output_length(self) -> int:
        configured = os.getenv(self.pdf_zlib_max_output_length_env_name, "").strip()
        if not configured:
            return self.default_pdf_zlib_max_output_length

        try:
            value = int(configured)
        except ValueError:
            return self.default_pdf_zlib_max_output_length

        return max(0, value)

    def _stringify_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            key: (
                value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
            )
            for key, value in metadata.items()
        }
