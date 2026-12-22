from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ExtractionMethod(str, Enum):
    """How text is pulled out of a PDF before it is written as Markdown."""

    PYPDF = "pypdf"
    OCR = "ocr"


class ExtractedPage(BaseModel):
    number: int = Field(description="1-based page number in the source PDF.")
    text: str = ""


class FigureCounts(BaseModel):
    """What reading the figures of one Rendition has given so far."""

    read: int = Field(description="Figures read, with or without values.")
    values: int = Field(description="Values kept.")
    failed: int = Field(description="Figures that could not be read; reading again retries them.")

    def describe(self) -> str:
        text = f"{self.values} values from {self.read} figures"
        return f"{text}, {self.failed} failed" if self.failed else text

    @classmethod
    def total(cls, outcomes: list[FileOutcome]) -> FigureCounts | None:
        """Of the Renditions written; None when they have no figures or none were to be read."""
        counts = [o.figures for o in outcomes if o.status == "written" and o.figures]
        total = cls(
            read=sum(c.read for c in counts),
            values=sum(c.values for c in counts),
            failed=sum(c.failed for c in counts),
        )
        return total if total.read or total.failed else None


class FileOutcome(BaseModel):
    source: str = Field(description="PDF file name, relative to the source directory.")
    method: ExtractionMethod
    status: Literal["written", "skipped", "failed"]
    output_path: str | None = None
    error: str | None = None
    duration_s: float = 0.0
    figures: FigureCounts | None = Field(
        default=None, description="OCR only: None when the figures were not read."
    )


class BatchExtractionRequest(BaseModel):
    source_dir: str = Field(
        default="",
        description="Folder with PDFs, relative to the server's source root. Empty = the root.",
    )
    output_dir: str = Field(
        default="",
        description="Folder for the Markdown output, relative to the server's output root. "
        "Empty = the root, where the Markdown Renditions live.",
    )
    dois: list[str] | None = Field(
        default=None,
        description="Only these Documents (PDFs in the source folder); empty = every PDF.",
    )
    methods: list[ExtractionMethod] = Field(
        default_factory=lambda: [ExtractionMethod.PYPDF, ExtractionMethod.OCR],
        min_length=1,
    )
    overwrite: bool = Field(
        default=False,
        description="Re-extract PDFs that already have a Markdown file.",
    )
    read_figures: bool = Field(
        default=True,
        description="OCR only: also read the values printed in figures, about 6 s per figure.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="OCR only. Empty = the OCR model's registry value.",
    )
    max_tokens: int | None = Field(
        default=None, ge=1, description="OCR only. Empty = the OCR model's registry value."
    )
    request_timeout: float | None = Field(
        default=None,
        gt=0,
        description="OCR only, in seconds. Empty = the OCR model's registry value.",
    )


class BatchExtractionReport(BaseModel):
    source_dir: str
    output_dir: str
    started_at: str
    finished_at: str | None = None
    total: int = 0
    outcomes: list[FileOutcome] = Field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status == status)

    def summary(self) -> dict[str, int]:
        return {
            "total": self.total,
            "written": self.count("written"),
            "skipped": self.count("skipped"),
            "failed": self.count("failed"),
        }
