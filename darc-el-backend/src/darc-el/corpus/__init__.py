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
    from_earlier_ocr,
    indexing_status,
    pdf_page_count,
    read_rendition,
)
from .figures import (
    FigureReading,
    FigureValue,
    figure_block,
    figure_block_spans,
    figure_reading_at,
    without_figure_blocks,
)
from .records import ChunkRecords, IndexingRecord, TextExtractionOutcome, TextExtractionOutcomes
from .renditions import (
    TEXT_VERSION,
    FiguresRead,
    Page,
    RenditionDocument,
    RenditionStore,
    SourceText,
    body_hash,
    cut_back_matter,
    figures_read,
    fingerprint,
    misplaced_ocr,
    ocr_text_hash,
    page_starts,
    rendition_file,
    split_pages,
    with_frontmatter,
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
    "FigureReading",
    "FigureValue",
    "FiguresRead",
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
    "body_hash",
    "cut_back_matter",
    "document_pdfs",
    "extraction_status",
    "figure_block",
    "figure_block_spans",
    "figure_reading_at",
    "figures_read",
    "file_stem_for_doi",
    "fingerprint",
    "folder_inside",
    "from_earlier_ocr",
    "indexing_status",
    "misplaced_ocr",
    "ocr_text_hash",
    "page_starts",
    "pdf_page_count",
    "read_rendition",
    "rendition_file",
    "split_pages",
    "with_frontmatter",
    "without_figure_blocks",
]
