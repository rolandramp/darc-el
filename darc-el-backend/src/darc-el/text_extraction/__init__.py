"""Text Extraction: turning a Document's PDF into a Markdown Rendition (GLOSSARY.md).

The pypdf and OCR Text Extraction Methods, PDF page reading, writing Markdown Renditions where
the Corpus says they live, and the Text Extraction Outcomes. `start(request)` is its Background
Operation; its HTTP routes are in `text_extraction.routes`.
"""

from __future__ import annotations

from .figure_operation import FIGURES_KIND, FigureReadingRequest, start_figures
from .figures import Figure, number_and_unit, tagged_figures
from .markdown import MarkdownExtractionService, ProgressCallback, StopExtraction
from .models import (
    BatchExtractionReport,
    BatchExtractionRequest,
    ExtractedPage,
    ExtractionMethod,
    FigureCounts,
    FileOutcome,
)
from .ocr import (
    OcrService,
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
    estimate_image_tokens,
    parse_page_spec,
)
from .ocr_request import OcrDocumentResult, OcrMode, OcrPageResult
from .operation import KIND, ExtractionWorkspace, SourceFolderMissing, start
from .outcomes import REPORT_FILE_NAME, TextExtractionOutcomes, load_report, merge_reports
from .pdf_pages import (
    DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS,
    DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH,
    PDF_STREAM_PARSING_MAX_TOKENS_ENV,
    PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV,
    pdf_stream_parsing_max_tokens,
    pdf_zlib_max_output_length,
    read_pdf_pages,
)

__all__ = [
    "DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS",
    "DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH",
    "FIGURES_KIND",
    "KIND",
    "PDF_STREAM_PARSING_MAX_TOKENS_ENV",
    "PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV",
    "REPORT_FILE_NAME",
    "BatchExtractionReport",
    "BatchExtractionRequest",
    "ExtractedPage",
    "ExtractionMethod",
    "ExtractionWorkspace",
    "Figure",
    "FigureCounts",
    "FigureReadingRequest",
    "FileOutcome",
    "MarkdownExtractionService",
    "OcrDocumentResult",
    "OcrMode",
    "OcrPageResult",
    "OcrService",
    "ProgressCallback",
    "SourceFolderMissing",
    "StopExtraction",
    "TextExtractionOutcomes",
    "UnsupportedOcrInputError",
    "describe_ocr_unavailable",
    "estimate_image_tokens",
    "load_report",
    "merge_reports",
    "number_and_unit",
    "parse_page_spec",
    "pdf_stream_parsing_max_tokens",
    "pdf_zlib_max_output_length",
    "read_pdf_pages",
    "start",
    "start_figures",
    "tagged_figures",
]
