"""Figure Reference Set: what people recorded by hand for a sample of figures (GLOSSARY.md).

Draws the sample, writes and reads the workbook it is recorded in, and scores the `ocr_figures`
Renditions against it. It is only used by `figure_reference_cli.py`.
"""

from __future__ import annotations

from .images import write_images
from .sample import SampledFigure, SampleTooSmall, draw_sample
from .scoring import Scores, estimated_line, score_figures, scores_table, verdicts_workbook
from .workbook import (
    RecordedFigure,
    SheetMistakes,
    WorkbookDamaged,
    new_workbook,
    read_recorded,
    read_sample,
)

__all__ = [
    "RecordedFigure",
    "SampleTooSmall",
    "SampledFigure",
    "Scores",
    "SheetMistakes",
    "WorkbookDamaged",
    "draw_sample",
    "estimated_line",
    "new_workbook",
    "read_recorded",
    "read_sample",
    "score_figures",
    "scores_table",
    "verdicts_workbook",
    "write_images",
]
