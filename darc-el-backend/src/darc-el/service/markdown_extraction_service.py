from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.extraction import (
    BatchExtractionReport,
    ExtractedPage,
    ExtractionMethod,
    FileOutcome,
)
from core.ocr_request import OcrMode
from pydantic import BaseModel, ConfigDict, Field
from service.document_service import DocumentService

ProgressCallback = Callable[[FileOutcome, int, int], None]
REPORT_FILE_NAME = "_report.json"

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


def load_report(output_dir: Path) -> BatchExtractionReport | None:
    """The merged extraction report in `output_dir`, or None when there is none or it is unreadable."""
    path = output_dir / REPORT_FILE_NAME
    if not path.is_file():
        return None
    try:
        return BatchExtractionReport.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def merge_reports(
    previous: BatchExtractionReport | None, latest: BatchExtractionReport
) -> BatchExtractionReport:
    """Last outcome per (PDF, method). A `skipped` outcome never replaces an earlier one:
    it only says the Markdown was already there."""
    outcomes: dict[tuple[str, str], FileOutcome] = {}
    for outcome in previous.outcomes if previous else []:
        outcomes[(outcome.source, outcome.method.value)] = outcome
    for outcome in latest.outcomes:
        key = (outcome.source, outcome.method.value)
        if outcome.status == "skipped" and key in outcomes:
            continue
        outcomes[key] = outcome
    return latest.model_copy(update={"outcomes": list(outcomes.values()), "total": len(outcomes)})


def drop_report_entries(output_dir: Path, source: str) -> None:
    """Forget every outcome for one PDF, e.g. after its Document was deleted."""
    report = load_report(output_dir)
    if report is None:
        return
    kept = [outcome for outcome in report.outcomes if outcome.source != source]
    if len(kept) == len(report.outcomes):
        return
    report = report.model_copy(update={"outcomes": kept, "total": len(kept)})
    (output_dir / REPORT_FILE_NAME).write_text(report.model_dump_json(indent=2), encoding="utf-8")


class MarkdownExtractionService(BaseModel):
    """Turn PDFs into one Markdown file per PDF and extraction method."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_service: DocumentService = Field(default_factory=DocumentService)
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
            metadata, page_texts = self.document_service.extract_pdf_pages(data)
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

    def extract_file(self, pdf_path: Path, method: ExtractionMethod, target: Path) -> None:
        pages, meta = self.extract_pages(pdf_path, method)
        markdown = self.render_markdown(pdf_path.name, method, pages, meta)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted run never leaves a partial .md that a
        # later run would treat as done and skip.
        temp_path = target.with_name(target.name + ".tmp")
        temp_path.write_text(markdown, encoding="utf-8")
        os.replace(temp_path, target)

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
        return output_dir / method.value / f"{pdf_path.stem}.md"

    def extract_directory(
        self,
        source_dir: Path,
        output_dir: Path,
        methods: list[ExtractionMethod],
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> BatchExtractionReport:
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        report = self.extract_files(
            self.find_pdfs(source_dir), output_dir, methods, overwrite, on_progress
        )
        report.source_dir = str(source_dir)
        self.write_report(output_dir, report)
        return report

    @staticmethod
    def write_report(output_dir: Path, report: BatchExtractionReport) -> BatchExtractionReport:
        """Merge `report` into `<output_dir>/_report.json` and return what was written.

        The file keeps the last outcome per PDF and method, so a failure stays
        visible after later jobs that touched other files.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        merged = merge_reports(load_report(output_dir), report)
        (output_dir / REPORT_FILE_NAME).write_text(
            merged.model_dump_json(indent=2), encoding="utf-8"
        )
        return merged

    def extract_files(
        self,
        pdfs: list[Path],
        output_dir: Path,
        methods: list[ExtractionMethod],
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> BatchExtractionReport:
        """Extract the given PDFs; existing Markdown is skipped unless `overwrite`."""
        # Fast method first, so pypdf output is usable while OCR is still running.
        ordered_methods = sorted(set(methods), key=lambda m: m != ExtractionMethod.PYPDF)
        report = BatchExtractionReport(
            source_dir=str(pdfs[0].parent) if pdfs else "",
            output_dir=str(output_dir),
            started_at=_now_iso(),
            total=len(pdfs) * len(ordered_methods),
        )

        for method in ordered_methods:
            aborted_reason: str | None = None
            for pdf_path in pdfs:
                outcome, server_unreachable = self._process_one(
                    pdf_path, method, output_dir, overwrite, aborted_reason
                )
                if server_unreachable and aborted_reason is None:
                    aborted_reason = f"Skipped after earlier failure: {outcome.error}"
                report.outcomes.append(outcome)
                if on_progress is not None:
                    on_progress(outcome, len(report.outcomes), report.total)

        report.finished_at = _now_iso()
        return report

    def _process_one(
        self,
        pdf_path: Path,
        method: ExtractionMethod,
        output_dir: Path,
        overwrite: bool,
        aborted_reason: str | None,
    ) -> tuple[FileOutcome, bool]:
        """Extract one PDF; the flag is True when the extraction server was unreachable."""
        target = self.target_path(output_dir, method, pdf_path)
        base = {"source": pdf_path.name, "method": method, "output_path": str(target)}

        if target.exists() and not overwrite:
            return FileOutcome(status="skipped", **base), False
        if aborted_reason is not None:
            return FileOutcome(status="failed", error=aborted_reason, **base), False

        started = time.perf_counter()
        try:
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
            **base,
        )
        return outcome, False


__all__ = [
    "MarkdownExtractionService",
    "REPORT_FILE_NAME",
    "drop_report_entries",
    "load_report",
    "merge_reports",
]
