"""Export a run's Property Findings as CSV: one row per value, one row for a Finding without values."""

from __future__ import annotations

import csv
import io

from .models import AnalysisRun, StoredFinding, json_schema_display, parameter_display

CSV_COLUMNS = (
    "run_id",
    "doi",
    "file_name",
    "property",
    "method",
    "rendition",
    "model",
    "prompt_version",
    "settings",
    "chunk_version",
    "figure_documents",
    "temperature",
    "max_tokens",
    "top_p",
    "reasoning_effort",
    "seed",
    "presence_penalty",
    "top_k",
    "use_json_schema",
    "reported",
    "finding_verified",
    "quantity",
    "value",
    "unit",
    "normalized_value",
    "material",
    "conditions",
    "statement",
    "page",
    "evidence_verified",
    "evidence_from_figure",
    "evidence",
    "pages_asked",
    "pages_failed",
)


def finding_rows(run: AnalysisRun, finding: StoredFinding) -> list[dict[str, object]]:
    """The rows of one Finding of the run. The Chunk version is the run's: the same Finding may
    be shared by a run that knew the version under another name. Empty when not recorded.
    `figure_documents` counts the run's Documents whose text held values read from figures."""

    def parameter(value: object) -> object:
        # "Not sent" is written as a dash, "not recorded" as an empty cell.
        return parameter_display(value, max_tokens=finding.max_tokens, not_recorded="")

    base = {
        "run_id": run.id,
        "doi": finding.doi,
        "file_name": finding.file_name,
        "property": finding.property.value,
        "method": finding.method.value,
        "rendition": finding.rendition.value,
        "model": finding.model,
        "prompt_version": finding.prompt_version,
        "settings": run.settings,
        "chunk_version": run.chunk_version,
        "figure_documents": run.figure_documents,
        "temperature": parameter(finding.temperature),
        "max_tokens": finding.max_tokens,
        "top_p": parameter(finding.top_p),
        "reasoning_effort": parameter(finding.reasoning_effort),
        "seed": parameter(finding.seed),
        "presence_penalty": parameter(finding.presence_penalty),
        "top_k": parameter(finding.top_k),
        "use_json_schema": json_schema_display(finding.use_json_schema, not_recorded=""),
        "reported": finding.reported,
        "finding_verified": finding.verified,
        "pages_asked": finding.pages_asked,
        "pages_failed": finding.pages_failed,
    }
    rows = [
        {
            **base,
            "quantity": value.quantity.value,
            "value": value.value,
            "unit": value.unit,
            "normalized_value": value.normalized_value,
            "material": value.material,
            "conditions": value.conditions,
            "page": value.evidence.page,
            "evidence_verified": value.evidence.verified,
            "evidence_from_figure": value.evidence.from_figure,
            "evidence": value.evidence.quote,
        }
        for value in finding.values
    ]
    if finding.statement:
        rows.append(
            {
                **base,
                "statement": finding.statement.text,
                "page": finding.statement.evidence.page,
                "evidence_verified": finding.statement.evidence.verified,
                "evidence_from_figure": finding.statement.evidence.from_figure,
                "evidence": finding.statement.evidence.quote,
            }
        )
    return rows or [base]


def findings_to_csv(run: AnalysisRun, findings: list[StoredFinding]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for finding in sorted(findings, key=lambda f: (f.doi, f.property.value)):
        for row in finding_rows(run, finding):
            writer.writerow({column: _cell(row.get(column)) for column in CSV_COLUMNS})
    return buffer.getvalue()


def _cell(value: object) -> object:
    return "" if value is None else value
