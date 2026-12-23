from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class OcrMode(str, Enum):
    """Task modes supported by OvisOCR3.

    Each mode maps to a prompt file in the model repository. Modes that are not
    listed here (figure captioning, cross-page tables, ...) would need extra inputs or
    post-processing and are intentionally out of scope. Chart parsing is only used on the figures
    of a page, by `OcrService.read_figure`.
    """

    PLAIN = "plain"
    MARKDOWN = "markdown"
    STRUCTURED = "structured"
    LAYOUT = "layout"
    KIE_OPEN = "kie_open"
    KIE_SCHEMA = "kie_schema"


class OcrPageResult(BaseModel):
    page_number: int = Field(description="1-based page number in the source document.")
    text: str = ""
    finish_reason: str | None = None
    image_tokens: int | None = Field(
        default=None,
        description="Estimated vision tokens billed for the rasterised page.",
    )


class OcrDocumentResult(BaseModel):
    file_name: str
    source_type: str
    mode: OcrMode
    model: str
    page_count: int = Field(description="Total pages in the source document.")
    pages: list[OcrPageResult] = Field(default_factory=list)
    text: str = Field(default="", description="Per-page text joined in page order.")
