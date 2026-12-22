"""Benchmark: scoring the Property Findings of Analysis Runs against the Ground Truth
(GLOSSARY.md).

Scoring each Document x Property, the summaries per run x Property, and the CSV and text output.
Findings are read through Analysis's analysis store; the few-shot Documents to leave out and
the possibly incomplete ones are given by the Workspace as plain values. Its HTTP route is in `benchmark.routes`.
"""

from __future__ import annotations

from .output import documents_to_csv, format_report, rows_to_csv
from .scoring import (
    VALUE_TOLERANCE,
    BenchmarkReport,
    BenchmarkRow,
    BenchmarkService,
    DocumentScore,
    NoGroundTruthInScope,
    score_document,
    summarize,
    value_matches,
)

__all__ = [
    "VALUE_TOLERANCE",
    "BenchmarkReport",
    "BenchmarkRow",
    "BenchmarkService",
    "DocumentScore",
    "NoGroundTruthInScope",
    "documents_to_csv",
    "format_report",
    "rows_to_csv",
    "score_document",
    "summarize",
    "value_matches",
]
