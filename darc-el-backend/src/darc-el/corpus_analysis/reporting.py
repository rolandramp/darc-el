"""Corpus Analysis: Analysis Runs over the whole Corpus, described rather than scored.

Gives the readiness of the Corpus per Rendition, the Corpus runs with the Documents each does
not cover, the combined Property Findings of several runs as one CSV, and the Reporting
Matrix: per Document, whether each Property is Reported, per Analysis Method.
None of it needs the Ground Truth; it only flags which Documents have one.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from typing import Any, Literal

from analysis import CSV_COLUMNS, AnalysisRun, StoredFinding, finding_rows, run_payload
from corpus import CorpusDocument, DocumentList
from pydantic import BaseModel, Field
from vocabulary import AnalysisMethod, Property

# A Reporting Matrix cell. Empty: the Document x Property was not analysed in that run.
MatrixCell = Literal["yes", "unverified", "no", "failed", ""]

FLAG_COLUMNS = ("in_ground_truth", "few_shot_example")
COMBINED_COLUMNS = (*CSV_COLUMNS[:3], *FLAG_COLUMNS, *CSV_COLUMNS[3:])

RunFindings = tuple[AnalysisRun, list[StoredFinding]]


def latest_corpus_run_ids(runs: Iterable[AnalysisRun]) -> list[str]:
    """The newest completed Corpus run per method x Rendition x model (runs newest first)."""
    chosen: dict[tuple[str, str, str], str] = {}
    for run in runs:
        group = (run.method.value, run.rendition.value, run.model)
        if run.scope == "corpus" and run.state == "completed" and group not in chosen:
            chosen[group] = run.id
    return list(chosen.values())


def not_covered(run: AnalysisRun, corpus_dois: Iterable[str]) -> list[str]:
    """Corpus Documents the run has no Finding for: added later, or not ready when it ran."""
    covered = set(run.dois)
    return sorted(doi for doi in corpus_dois if doi not in covered)


def _flags(doi: str, ground_truth: set[str], few_shot: set[str]) -> dict[str, bool]:
    return {"in_ground_truth": doi in ground_truth, "few_shot_example": doi in few_shot}


def combined_findings_csv(
    runs: list[RunFindings], ground_truth: set[str], few_shot: set[str]
) -> str:
    """The Findings of every run in one long CSV: one row per value, as for a single run."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COMBINED_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for run, findings in runs:
        for finding in sorted(findings, key=lambda f: (f.doi, f.property.value)):
            flags = _flags(finding.doi, ground_truth, few_shot)
            for row in finding_rows(run, finding):
                row = {**row, **flags}
                writer.writerow({column: _cell(row.get(column)) for column in COMBINED_COLUMNS})
    return buffer.getvalue()


def matrix_cell(finding: StoredFinding | None, failed: bool) -> MatrixCell:
    if finding is not None:
        if not finding.reported:
            return "no"
        return "yes" if finding.verified else "unverified"
    return "failed" if failed else ""


def _run_labels(runs: list[AnalysisRun]) -> dict[str, str]:
    """A column label per run: method:rendition, plus the model, Chunk version, "keyword-search",
    "figures" (some text held values read from figures) or run id when needed."""
    with_model = len({run.model for run in runs}) > 1
    with_version = len({run.chunk_version for run in runs if run.chunk_version}) > 1
    retrieval = [run for run in runs if run.method is AnalysisMethod.RETRIEVAL]
    with_keywords = len({run.keyword_search for run in retrieval}) > 1
    with_figures = len({run.figure_documents > 0 for run in runs}) > 1
    labels: dict[str, str] = {}
    for run in runs:
        label = f"{run.method.value}:{run.rendition.value}"
        if with_model:
            label += f":{run.model}"
        if with_version and run.chunk_version:
            label += f":{run.chunk_version}"
        if with_keywords and run.keyword_search:
            label += ":keyword-search"
        if with_figures and run.figure_documents:
            label += ":figures"
        labels[run.id] = label
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    return {
        run_id: label if counts[label] == 1 else f"{label}:{run_id}"
        for run_id, label in labels.items()
    }


class ReportingMatrix(BaseModel):
    columns: list[str] = Field(description="doi, the flag columns, then Property:run label.")
    rows: list[dict[str, object]]


def reporting_matrix(
    runs: list[RunFindings],
    corpus_dois: Iterable[str],
    ground_truth: set[str],
    few_shot: set[str],
) -> ReportingMatrix:
    """One row per Document of the runs, plus the whole Corpus if one has scope corpus.

    A Document analysed but since deleted from the Corpus keeps its row.
    """
    labels = _run_labels([run for run, _ in runs])
    properties = [prop for prop in Property if any(prop in run.properties for run, _ in runs)]
    cell_columns = [
        (run, prop, f"{prop.value}:{labels[run.id]}")
        for prop in properties
        for run, _ in runs
        if prop in run.properties
    ]
    findings = {
        run.id: {(f.doi, f.property): f for f in run_findings} for run, run_findings in runs
    }
    failed = {
        run.id: {(o.doi, o.property) for o in run.outcomes if o.status == "failed"}
        for run, _ in runs
    }
    dois: set[str] = set()
    if any(run.scope == "corpus" for run, _ in runs):
        dois.update(corpus_dois)
    for run, _ in runs:
        dois.update(run.dois)

    rows: list[dict[str, object]] = []
    for doi in sorted(dois):
        row: dict[str, object] = {"doi": doi, **_flags(doi, ground_truth, few_shot)}
        for run, prop, column in cell_columns:
            key = (doi, prop)
            row[column] = matrix_cell(findings[run.id].get(key), key in failed[run.id])
        rows.append(row)
    return ReportingMatrix(
        columns=["doi", *FLAG_COLUMNS, *(column for _, _, column in cell_columns)], rows=rows
    )


def matrix_to_csv(matrix: ReportingMatrix) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=matrix.columns, lineterminator="\n")
    writer.writeheader()
    for row in matrix.rows:
        writer.writerow(row)
    return buffer.getvalue()


class DocumentProblem(BaseModel):
    """Why a Document can't (yet) take part in a Corpus Analysis for one Rendition."""

    doi: str
    rendition: str
    stage: Literal["extraction", "indexing"]
    state: str
    error: str | None = None


class RenditionReadiness(BaseModel):
    extracted: int = 0
    indexed: int = 0


def readiness(
    documents: list[CorpusDocument],
) -> tuple[dict[str, RenditionReadiness], list[DocumentProblem]]:
    """Per Rendition, how many Documents are extracted and indexed; and every failure.

    A Rendition that was never extracted is not a problem; a failed or Stale one is.
    """
    counts: dict[str, RenditionReadiness] = {}
    problems: list[DocumentProblem] = []
    for document in documents:
        for name, status in document.renditions.items():
            ready = counts.setdefault(name, RenditionReadiness())
            if status.extraction.state == "exists":
                ready.extracted += 1
            elif status.extraction.state == "failed":
                problems.append(
                    DocumentProblem(
                        doi=document.doi,
                        rendition=name,
                        stage="extraction",
                        state="failed",
                        error=status.extraction.error,
                    )
                )
                continue
            if status.indexing.state == "indexed":
                ready.indexed += 1
            elif status.indexing.state in ("failed", "stale"):
                problems.append(
                    DocumentProblem(
                        doi=document.doi,
                        rendition=name,
                        stage="indexing",
                        state=status.indexing.state,
                        error=status.indexing.error,
                    )
                )
    return counts, problems


def overview(listing: DocumentList, runs: Iterable[AnalysisRun]) -> dict[str, Any]:
    """The Corpus Analysis overview: readiness, problems and the Corpus runs among `runs`."""
    documents = listing.documents
    counts, problems = readiness(documents)
    corpus_dois = [document.doi for document in documents]
    corpus_runs = [run for run in runs if run.scope == "corpus"]
    payloads = []
    for run in corpus_runs:
        payload = run_payload(run, with_outcomes=False)
        payload["not_covered"] = not_covered(run, corpus_dois)
        payloads.append(payload)
    return {
        "documents": len(documents),
        "readiness": {name: ready.model_dump() for name, ready in counts.items()},
        "problems": [problem.model_dump() for problem in problems],
        "index_error": listing.index_error,
        "runs": payloads,
        "latest_run_ids": latest_corpus_run_ids(corpus_runs),
    }


def _cell(value: object) -> object:
    return "" if value is None else value
