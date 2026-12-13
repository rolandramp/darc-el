"""PDF page reading for Text Extraction: the pypdf text of every page, and the PDF metadata."""

from __future__ import annotations

import io
import os
from typing import Any

DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH = 200_000_000
PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV = "PDF_ZLIB_MAX_OUTPUT_LENGTH"


def pdf_zlib_max_output_length() -> int:
    """The PDF decompression limit in bytes, from PDF_ZLIB_MAX_OUTPUT_LENGTH.

    Unset or not a number gives the default; a negative value counts as 0.
    """
    configured = os.getenv(PDF_ZLIB_MAX_OUTPUT_LENGTH_ENV, "").strip()
    if not configured:
        return DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH
    try:
        value = int(configured)
    except ValueError:
        return DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH
    return max(0, value)


def read_pdf_pages(data: bytes) -> tuple[dict[str, Any], list[str]]:
    """Return PDF metadata and the pypdf text of every page, in page order."""
    from pypdf import PdfReader, apply_configuration

    # Streams are decompressed lazily, so every page is read inside the configuration.
    with apply_configuration(zlib_maximum_output_length=pdf_zlib_max_output_length()):
        reader = PdfReader(io.BytesIO(data))
        page_texts = [page.extract_text() or "" for page in reader.pages]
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
