"""The Benchmark's output: the CSV tables and the compact text table for the CLI."""

from __future__ import annotations

import csv
import io

from pydantic import BaseModel

from .scoring import BenchmarkReport, BenchmarkRow, DocumentScore


def _csv(models: list[BaseModel], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for item in models:
        data = item.model_dump(mode="json")
        writer.writerow({c: "" if data.get(c) is None else data[c] for c in columns})
    return buffer.getvalue()


def rows_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.rows, list(BenchmarkRow.model_fields))


def documents_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.documents, list(DocumentScore.model_fields))


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _or_dash(value: object | None) -> str:
    return "-" if value is None else str(value)


def _group_label(row: BenchmarkRow) -> str:
    """All of a group's dimensions: method/rendition/model, temperature and max_tokens."""
    return (
        f"{row.method}/{row.rendition}/{row.model} "
        f"T={_or_dash(row.temperature)} max={_or_dash(row.max_tokens)}"
    )


def format_report(report: BenchmarkReport) -> str:
    """A compact table for the CLI, one line per run x Property, labelled by its group."""
    title = "method/rendition/model T max"
    width = max([len(title), *(len(_group_label(row)) for row in report.rows)])
    header = (
        f"{title:{width}} {'property':19} {'docs':>4} {'miss':>4} "
        f"{'P':>5} {'R':>5} {'F1':>5} {'acc':>5} {'found':>5} "
        f"{'valP':>5} {'valR':>5} {'unver':>5}"
    )
    lines = [header, "-" * len(header)]
    for row in report.rows:
        lines.append(
            f"{_group_label(row):{width}} {row.property.value:19} "
            f"{row.documents:>4} {row.missing:>4} "
            f"{_cell(row.precision):>5} {_cell(row.recall):>5} {_cell(row.f1):>5} "
            f"{_cell(row.accuracy):>5} {_cell(row.found_rate):>5} "
            f"{_cell(row.value_precision):>5} {_cell(row.value_recall):>5} "
            f"{_cell(row.unverified_rate):>5}"
        )
    lines.append("")
    lines.append(f"value tolerance ±{report.tolerance:.0%}")
    if report.excluded_dois:
        lines.append(f"excluded (few-shot sources): {', '.join(report.excluded_dois)}")
    return "\n".join(lines)
