from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corpus import TEXT_VERSION, figures_read, rendition_file
from infra import tracing
from infra.doi import doi_from_file_stem
from pydantic import BaseModel, ConfigDict, Field
from vocabulary import Rendition

from .figures import add_figure_values, server_unreachable
from .models import (
    BatchExtractionReport,
    ExtractedPage,
    ExtractionMethod,
    FigureCounts,
    FileOutcome,
)
from .ocr_request import OcrMode
from .outcomes import TextExtractionOutcomes
from .pdf_pages import read_pdf_pages

ProgressCallback = Callable[[FileOutcome, int, int], None]

_BLANK_RUNS = re.compile(r"\n{3,}")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_connection_error(error: Exception) -> bool:
    """True when the OCR server itself is unreachable, so every later file would fail too."""
    try:
        from openai import APIConnectionError
    except ImportError:  # pragma: no cover - openai is a hard dependency
        APIConnectionError = ()  # type: ignore[assignment]
    return isinstance(error, (ConnectionError, APIConnectionError))


def _clean_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _BLANK_RUNS.sub("\n\n", normalized).strip()


def _yaml_value(value: Any) -> str:
    # JSON scalars are valid YAML and quote anything awkward in file names or titles.
    return json.dumps(value, ensure_ascii=False)


class StopExtraction(Exception):
    """Raised by an `on_progress` callback to end the batch after the file it was told about.

    The batch then returns the outcomes so far, like a finished one.
    """


class MarkdownExtractionService(BaseModel):
    """Turn PDFs into one Markdown file per PDF and extraction method."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ocr_service: Any | None = Field(
        default=None,
        description="OcrService (or a fake with the same ocr_document signature). Needed for 'ocr'.",
    )

    # -- single file ----------------------------------------------------

    def extract_pages(
        self, pdf_path: Path, method: ExtractionMethod
    ) -> tuple[list[ExtractedPage], dict[str, Any]]:
        data = pdf_path.read_bytes()

        if method == ExtractionMethod.PYPDF:
            metadata, page_texts = read_pdf_pages(data)
            pages = [
                ExtractedPage(number=index, text=_clean_text(text))
                for index, text in enumerate(page_texts, start=1)
            ]
            meta: dict[str, Any] = {"page_count": metadata["page_count"]}
            title = (metadata.get("pdf_metadata") or {}).get("/Title")
            if title:
                meta["title"] = str(title)
            return pages, meta

        if method == ExtractionMethod.OCR:
            if self.ocr_service is None:
                raise RuntimeError("OCR extraction requested but no OCR service is configured")
            result = self.ocr_service.ocr_document(
                file_name=pdf_path.name,
                content_type="application/pdf",
                data=data,
                mode=OcrMode.MARKDOWN,
            )
            pages = [
                ExtractedPage(number=page.page_number, text=_clean_text(page.text))
                for page in result.pages
            ]
            return pages, {"page_count": result.page_count, "model": result.model}

        raise ValueError(f"Unsupported extraction method: {method}")  # pragma: no cover

    def render_markdown(
        self,
        source_name: str,
        method: ExtractionMethod,
        pages: list[ExtractedPage],
        meta: dict[str, Any],
    ) -> str:
        frontmatter = {
            "source": source_name,
            "method": method.value,
            **meta,
            "text_version": TEXT_VERSION,
            "extracted_at": _now_iso(),
        }
        lines = ["---"]
        lines.extend(f"{key}: {_yaml_value(value)}" for key, value in frontmatter.items())
        lines.extend(["---", "", f"# {Path(source_name).stem}", ""])
        for page in pages:
            lines.extend([f"## Page {page.number}", ""])
            if page.text:
                lines.extend([page.text, ""])
        return "\n".join(lines).rstrip() + "\n"

    def extract_file(
        self, pdf_path: Path, method: ExtractionMethod, target: Path, read_figures: bool = True
    ) -> FigureCounts | None:
        """Write the Rendition; the figures of an OCR one are read before unless told not to."""
        pages, meta = self.extract_pages(pdf_path, method)
        markdown = self.render_markdown(pdf_path.name, method, pages, meta)
        figures = None
        if method == ExtractionMethod.OCR and read_figures:
            markdown, figures = add_figure_values(self.ocr_service, pdf_path.read_bytes(), markdown)
        self._write(target, markdown)
        return figures

    @staticmethod
    def _write(target: Path, markdown: str, newline: str | None = None) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted run never leaves a partial .md that a
        # later run would treat as done and skip.
        temp_path = target.with_name(target.name + ".tmp")
        temp_path.write_text(markdown, encoding="utf-8", newline=newline)
        os.replace(temp_path, target)

    def read_figures(
        self,
        pdf_path: Path,
        target: Path,
        before_figure: Callable[[int, int], None],
        *,
        trace_session: str | None = None,
    ) -> tuple[FileOutcome, bool]:
        """Add the values of the figures not read yet to an existing OCR Rendition, which is
        written only once all of them are done. The flag is True when the OCR server was
        unreachable. StopExtraction, raised by `before_figure`, passes through."""
        base = {
            "source": pdf_path.name,
            "method": ExtractionMethod.OCR,
            "output_path": str(target),
        }
        started = time.perf_counter()
        try:
            raw = target.read_bytes().decode("utf-8")
            newline = "\r\n" if "\r\n" in raw else "\n"
            markdown = raw.replace("\r\n", "\n")
            earlier = figures_read(markdown)
            if earlier is not None and not earlier.failed:
                figures = FigureCounts(read=earlier.read, values=earlier.values, failed=0)
                return FileOutcome(status="skipped", figures=figures, **base), False
            with tracing.trace_scope(
                "text-extraction",
                session_id=trace_session,
                metadata=self._trace_metadata(pdf_path),
            ):
                markdown, figures = add_figure_values(
                    self.ocr_service, pdf_path.read_bytes(), markdown, before_figure
                )
            self._write(target, markdown, newline)
        except StopExtraction:
            raise
        except Exception as exc:
            outcome = FileOutcome(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                duration_s=round(time.perf_counter() - started, 3),
                **base,
            )
            return outcome, server_unreachable(exc)
        duration = round(time.perf_counter() - started, 3)
        return FileOutcome(status="written", duration_s=duration, figures=figures, **base), False

    # -- batch ----------------------------------------------------------

    @staticmethod
    def find_pdfs(source_dir: Path) -> list[Path]:
        return sorted(
            (
                path
                for path in source_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: path.name.lower(),
        )

    @staticmethod
    def target_path(output_dir: Path, method: ExtractionMethod, pdf_path: Path) -> Path:
        """Where the Rendition is written: the Corpus decides."""
        return rendition_file(output_dir, Rendition(method.value), pdf_path.stem)

    def extract_directory(
        self,
        source_dir: Path,
        output_dir: Path,
        methods: list[ExtractionMethod],
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
        *,
        trace_session: str | None = None,
        read_figures: bool = True,
    ) -> BatchExtractionReport:
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        report = self.extract_files(
            self.find_pdfs(source_dir),
            output_dir,
            methods,
            overwrite,
            on_progress,
            trace_session=trace_session,
            read_figures=read_figures,
        )
        report.source_dir = str(source_dir)
        self.write_report(output_dir, report)
        return report

    @staticmethod
    def write_report(output_dir: Path, report: BatchExtractionReport) -> BatchExtractionReport:
        """Merge `report` into the Text Extraction Outcomes of `output_dir`; return what was kept."""
        return TextExtractionOutcomes(output_dir).merge(report)

    def extract_files(
        self,
        pdfs: list[Path],
        output_dir: Path,
        methods: list[ExtractionMethod],
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
        *,
        trace_session: str | None = None,
        read_figures: bool = True,
    ) -> BatchExtractionReport:
        """Extract the given PDFs; existing Markdown is skipped unless `overwrite`.

        `on_progress` may raise StopExtraction to end the batch after the file it was given.
        Each OCR'd PDF is one Langfuse Trace, in the Session `trace_session` when given (the
        Background Operation that runs the batch).
        """
        # Fast method first, so pypdf output is usable while OCR is still running.
        ordered_methods = sorted(set(methods), key=lambda m: m != ExtractionMethod.PYPDF)
        report = BatchExtractionReport(
            source_dir=str(pdfs[0].parent) if pdfs else "",
            output_dir=str(output_dir),
            started_at=_now_iso(),
            total=len(pdfs) * len(ordered_methods),
        )

        try:
            for method in ordered_methods:
                aborted_reason: str | None = None
                for pdf_path in pdfs:
                    outcome, server_down = self._process_one(
                        pdf_path,
                        method,
                        output_dir,
                        overwrite,
                        aborted_reason,
                        trace_session=trace_session,
                        read_figures=read_figures,
                    )
                    if server_down and aborted_reason is None:
                        aborted_reason = f"Skipped after earlier failure: {outcome.error}"
                    report.outcomes.append(outcome)
                    if on_progress is not None:
                        on_progress(outcome, len(report.outcomes), report.total)
        except StopExtraction:
            pass

        report.finished_at = _now_iso()
        return report

    def _process_one(
        self,
        pdf_path: Path,
        method: ExtractionMethod,
        output_dir: Path,
        overwrite: bool,
        aborted_reason: str | None,
        *,
        trace_session: str | None = None,
        read_figures: bool = True,
    ) -> tuple[FileOutcome, bool]:
        """Extract one PDF; the flag is True when the extraction server was unreachable."""
        target = self.target_path(output_dir, method, pdf_path)
        base = {"source": pdf_path.name, "method": method, "output_path": str(target)}

        if target.exists() and not overwrite:
            return FileOutcome(status="skipped", **base), False
        if aborted_reason is not None:
            return FileOutcome(status="failed", error=aborted_reason, **base), False

        figures = None
        started = time.perf_counter()
        try:
            if method == ExtractionMethod.OCR:
                with tracing.trace_scope(
                    "text-extraction",
                    session_id=trace_session,
                    metadata=self._trace_metadata(pdf_path),
                ):
                    figures = self.extract_file(pdf_path, method, target, read_figures)
            else:  # no model call: nothing to trace
                self.extract_file(pdf_path, method, target)
        except Exception as exc:
            outcome = FileOutcome(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                duration_s=round(time.perf_counter() - started, 3),
                **base,
            )
            # An unreachable server would fail every later file too: the caller
            # then skips the rest of this method instead of retrying each one.
            return outcome, _is_connection_error(exc)

        outcome = FileOutcome(
            status="written",
            duration_s=round(time.perf_counter() - started, 3),
            figures=figures,
            **base,
        )
        return outcome, False

    def _trace_metadata(self, pdf_path: Path) -> dict[str, Any]:
        """The Document (its DOI, or the file name when it isn't named after one), the OCR model
        and its effective Model Parameters."""
        try:
            document = doi_from_file_stem(pdf_path.stem)
        except ValueError:
            document = pdf_path.name
        parameters = getattr(self.ocr_service, "model_parameters", None)
        recorded = parameters() if callable(parameters) else None
        recorded = dict(recorded) if isinstance(recorded, Mapping) else {}
        return {"doi": document, **recorded}


__all__ = ["MarkdownExtractionService", "ProgressCallback", "StopExtraction"]
