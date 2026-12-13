"""Text Extraction Outcomes: what the latest attempt per PDF and Text Extraction Method ended with.

They are kept in `_report.json` in the extracted folder. Only this module knows that file and
its format: everything else goes through `TextExtractionOutcomes`.
"""

from __future__ import annotations

from pathlib import Path

from .models import BatchExtractionReport, FileOutcome

REPORT_FILE_NAME = "_report.json"


def load_report(output_dir: Path) -> BatchExtractionReport | None:
    """Every kept Text Extraction Outcome of `output_dir`, or None when there are none or the file is unreadable."""
    return TextExtractionOutcomes(output_dir).report()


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


class TextExtractionOutcomes:
    """The Text Extraction Outcomes of one extracted folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def path(self) -> Path:
        return self.root / REPORT_FILE_NAME

    def report(self) -> BatchExtractionReport | None:
        """Every kept outcome, or None when there is no file or it is unreadable."""
        if not self.path.is_file():
            return None
        try:
            return BatchExtractionReport.model_validate_json(self.path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def last(self) -> dict[tuple[str, str], FileOutcome]:
        """(PDF file name, Text Extraction Method value) -> the last outcome."""
        report = self.report()
        return {
            (outcome.source, outcome.method.value): outcome
            for outcome in (report.outcomes if report else [])
        }

    def merge(self, batch: BatchExtractionReport) -> BatchExtractionReport:
        """Keep the last outcome per PDF and method from `batch`, so a failure stays visible
        after later batches that touched other files. Returns what was written."""
        self.root.mkdir(parents=True, exist_ok=True)
        merged = merge_reports(self.report(), batch)
        self._write(merged)
        return merged

    def forget(self, source: str) -> None:
        """Forget every outcome for one PDF, e.g. after its Document was deleted."""
        report = self.report()
        if report is None:
            return
        kept = [outcome for outcome in report.outcomes if outcome.source != source]
        if len(kept) == len(report.outcomes):
            return
        self._write(report.model_copy(update={"outcomes": kept, "total": len(kept)}))

    def _write(self, report: BatchExtractionReport) -> None:
        self.path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


__all__ = ["REPORT_FILE_NAME", "TextExtractionOutcomes", "load_report", "merge_reports"]
