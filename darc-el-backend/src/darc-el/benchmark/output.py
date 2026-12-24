"""The Benchmark's output: the CSV tables and the compact text table for the CLI."""

from __future__ import annotations

import csv
import io

from analysis import NULLABLE_PARAMETERS, parameter_display, parameters_recorded
from vocabulary import AnalysisMethod

from .scoring import BenchmarkReport, BenchmarkRow, DocumentScore


def _csv(models: list[BenchmarkRow] | list[DocumentScore], columns: list[str]) -> str:
    """One CSV row per item. A Model Parameter that was not sent is written as a dash, one
    that was not recorded (and any other None) as an empty cell."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for item in models:
        data = item.model_dump(mode="json")
        for name in NULLABLE_PARAMETERS:
            data[name] = parameter_display(data[name], max_tokens=item.max_tokens, not_recorded="")
        writer.writerow({c: "" if data.get(c) is None else data[c] for c in columns})
    return buffer.getvalue()


def rows_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.rows, list(BenchmarkRow.model_fields))


def documents_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.documents, list(DocumentScore.model_fields))


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _group_label(row: BenchmarkRow) -> str:
    """A group's dimensions but the Prompt Set Versions, of which a line shows its Property's
    in a column of its own: method/rendition/model and the Model Parameters, with `?`
    for "not recorded" and a dash for "not sent", e.g. `T=0.0 max=2048 p=– effort=high`.
    To keep it short, seed, presence_penalty and top_k are shown only when sent, and
    use_json_schema only when off (not recorded counts as on), e.g. ` seed=1 schema=off`. The
    settings are shown for the Retrieval Method only, as Prompted ones don't differ, and the
    number of Documents with figure values only when there are some, e.g. ` figures=3`."""

    def parameter(value: object) -> object:
        return parameter_display(value, max_tokens=row.max_tokens, not_recorded="?")

    max_tokens = row.max_tokens if parameters_recorded(row.max_tokens) else "?"
    label = (
        f"{row.method}/{row.rendition}/{row.model} "
        f"T={parameter(row.temperature)} max={max_tokens} "
        f"p={parameter(row.top_p)} effort={parameter(row.reasoning_effort)}"
    )
    for name, value in (
        ("seed", row.seed),
        ("presence", row.presence_penalty),
        ("top_k", row.top_k),
    ):
        if value is not None:
            label += f" {name}={value}"
    if row.use_json_schema is False:
        label += " schema=off"
    if row.method == AnalysisMethod.RETRIEVAL.value:
        label += f" {row.settings}"
    if row.figure_documents:
        label += f" figures={row.figure_documents}"
    return label


def format_report(report: BenchmarkReport) -> str:
    """A compact table for the CLI, one line per run x Property, labelled by its group and the
    Prompt Set Version of the Property (`?` when not recorded)."""
    title = "method/rendition/model T max p effort"
    width = max([len(title), *(len(_group_label(row)) for row in report.rows)])
    versions = [row.prompt_version or "?" for row in report.rows]
    version_width = max(len(text) for text in ("prompt set version", *versions))
    header = (
        f"{title:{width}} {'property':19} {'prompt set version':{version_width}} "
        f"{'docs':>4} {'miss':>4} "
        f"{'P':>5} {'R':>5} {'F1':>5} {'acc':>5} {'found':>5} "
        f"{'valP':>5} {'valR':>5} {'unver':>5}"
    )
    lines = [header, "-" * len(header)]
    for row, version in zip(report.rows, versions, strict=True):
        lines.append(
            f"{_group_label(row):{width}} {row.property.value:19} {version:{version_width}} "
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
    if report.possibly_incomplete:
        lines.append(f"possibly incomplete (one-page PDF): {', '.join(report.possibly_incomplete)}")
    return "\n".join(lines)
