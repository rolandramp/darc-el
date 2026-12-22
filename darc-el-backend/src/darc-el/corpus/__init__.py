"""Corpus: the Documents and their Markdown Renditions.

The bottom slice. It owns the PDFs named after their DOI, upload, the Document list and
deleting a Document, and reading Markdown Renditions: where each file lives, its pages, its back
matter and its fingerprint. It reaches Chunks and Text Extraction Outcomes only through the
`ChunkRecords` and `TextExtractionOutcomes` it declares, so it imports no other slice. Its HTTP
routes are in `corpus.routes`.
"""

from __future__ import annotations

from .documents import (
    EXTRACTION_OUTPUT_ROOT_ENV,
    EXTRACTION_SOURCE_ROOT_ENV,
    CorpusDocument,
    CorpusService,
    DocumentList,
    DuplicateDocument,
    ExtractionStatus,
    IndexingStatus,
    RenditionStatus,
    UploadRejected,
    document_pdfs,
    extraction_status,
    file_stem_for_doi,
    folder_inside,
    indexing_status,
    pdf_page_count,
)
from .records import ChunkRecords, IndexingRecord, TextExtractionOutcome, TextExtractionOutcomes
from .renditions import (
    TEXT_VERSION,
    Page,
    RenditionDocument,
    RenditionStore,
    SourceText,
    cut_back_matter,
    fingerprint,
    rendition_file,
    split_pages,
)

__all__ = [
    "EXTRACTION_OUTPUT_ROOT_ENV",
    "EXTRACTION_SOURCE_ROOT_ENV",
    "TEXT_VERSION",
    "ChunkRecords",
    "CorpusDocument",
    "CorpusService",
    "DocumentList",
    "DuplicateDocument",
    "ExtractionStatus",
    "IndexingRecord",
    "IndexingStatus",
    "Page",
    "RenditionDocument",
    "RenditionStatus",
    "RenditionStore",
    "SourceText",
    "TextExtractionOutcome",
    "TextExtractionOutcomes",
    "UploadRejected",
    "cut_back_matter",
    "document_pdfs",
    "extraction_status",
    "file_stem_for_doi",
    "fingerprint",
    "folder_inside",
    "indexing_status",
    "pdf_page_count",
    "rendition_file",
    "split_pages",
]
