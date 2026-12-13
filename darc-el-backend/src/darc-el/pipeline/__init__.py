"""Pipeline: every stage from PDFs to the Benchmark in one Background Operation.

The Pipeline orders the stages (Text Extraction, Indexing, one Analysis Run per Analysis Method
and Rendition, the Benchmark), stops between them when cancelled, and reports each stage. The
Workspace hands it the slices that do the work: Corpus for the source PDFs, Ground Truth for the
Documents in scope, Text Extraction, Indexing, Analysis Runs and the Benchmark. `start(request)`
is its Background Operation; its HTTP routes are in `pipeline.routes`.
"""

from __future__ import annotations

from .operation import KIND, PipelineWorkspace, new_report, start
from .stages import (
    Pipeline,
    PipelineCancelled,
    PipelineEvents,
    PipelineReport,
    PipelineRequest,
    StageReport,
)

__all__ = [
    "KIND",
    "Pipeline",
    "PipelineCancelled",
    "PipelineEvents",
    "PipelineReport",
    "PipelineRequest",
    "PipelineWorkspace",
    "StageReport",
    "new_report",
    "start",
]
