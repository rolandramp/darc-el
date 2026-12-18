"""PDF page reading for Text Extraction: the pypdf text of every page, and the PDF metadata."""

from __future__ import annotations

import io
import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH = 200_000_000
PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV = "PDF_ZLIB_MAX_OUTPUT_LENGTH"

# pypdf's own default. A page whose content stream needs more is read as empty.
DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS = 2_000_000
PDF_STREAM_PARSING_MAX_TOKENS_ENV = "PDF_STREAM_PARSING_MAX_TOKENS"


def _limit_from_env(name: str, default: int) -> int:
    """A non-negative limit from the environment variable `name`.

    Unset or not a number gives the default; a negative value counts as 0.
    """
    configured = os.getenv(name, "").strip()
    if not configured:
        return default
    try:
        value = int(configured)
    except ValueError:
        return default
    return max(0, value)


def pdf_zlib_max_output_length() -> int:
    """The PDF decompression limit in bytes, from PDF_ZLIB_MAX_OUTPUT_LENGTH (0: no limit)."""
    return _limit_from_env(PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV, DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH)


def pdf_stream_parsing_max_tokens() -> int:
    """The token budget for parsing one content stream, from PDF_STREAM_PARSING_MAX_TOKENS.

    0 means no limit (pypdf itself would read 0 as an empty budget).
    """
    limit = _limit_from_env(PDF_STREAM_PARSING_MAX_TOKENS_ENV, DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS)
    return limit or sys.maxsize


def read_pdf_pages(data: bytes) -> tuple[dict[str, Any], list[str]]:
    """Return PDF metadata and the pypdf text of every page, in page order.

    A page that exceeds a pypdf limit gives empty text and a warning, so one oversized page
    (typically a huge vector figure) does not fail the whole document.
    """
    from pypdf import PdfReader, apply_configuration
    from pypdf.errors import LimitReachedError

    # Streams are decompressed lazily, so every page is read inside the configuration.
    with apply_configuration(
        zlib_maximum_output_length=pdf_zlib_max_output_length(),
        stream_parsing_work_maximum_count=pdf_stream_parsing_max_tokens(),
    ):
        reader = PdfReader(io.BytesIO(data))
        page_texts = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                page_texts.append(page.extract_text() or "")
            except LimitReachedError as error:
                logger.warning(
                    "pypdf limit reached on page %d, page read as empty: %s "
                    "(see %s and %s)",
                    number,
                    error,
                    PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV,
                    PDF_STREAM_PARSING_MAX_TOKENS_ENV,
                )
                page_texts.append("")
        metadata = {
            "page_count": len(reader.pages),
            "pdf_metadata": _stringify_metadata(reader.metadata or {}),
        }
    return metadata, page_texts


def _stringify_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (value if isinstance(value, (str, int, float, bool)) or value is None else str(value))
        for key, value in metadata.items()
    }
