"""Corpus Analysis: Analysis Runs over the whole Corpus, described rather than scored
(GLOSSARY.md).

Readiness per Rendition, the Corpus runs and which Documents they don't cover, choosing the
latest Corpus runs, the Reporting Matrix and the combined Property Findings export. The
Documents come from the Corpus's Document list, Analysis Runs and Property Findings through
Analysis's analysis store; the Ground Truth DOIs and the few-shot Documents are given by the
Workspace as plain values. Its HTTP routes are in `corpus_analysis.routes`.
"""

from __future__ import annotations

from .reporting import (
    DocumentProblem,
    MatrixCell,
    RenditionReadiness,
    ReportingMatrix,
    RunFindings,
    combined_findings_csv,
    latest_corpus_run_ids,
    matrix_to_csv,
    not_covered,
    overview,
    readiness,
    reporting_matrix,
)

__all__ = [
    "DocumentProblem",
    "MatrixCell",
    "RenditionReadiness",
    "ReportingMatrix",
    "RunFindings",
    "combined_findings_csv",
    "latest_corpus_run_ids",
    "matrix_to_csv",
    "not_covered",
    "overview",
    "readiness",
    "reporting_matrix",
]
