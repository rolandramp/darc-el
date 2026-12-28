"""Ground Truth: the hand-made expected values (GLOSSARY.md).

The expected values per Document and Property (`models`), what the rows of a file mean and
loading the workbook (`workbook`), reading an `.xlsx` or `.csv` import file (`file_reader`), and
the workbook file at its fixed path with the version it replaced: replace, restore, delete
(`workbook_file`). It imports no other slice. Its HTTP routes are in `ground_truth.routes`.
"""

from __future__ import annotations

from .file_reader import MAX_UPLOAD_BYTES, read_ground_truth_file
from .models import DocumentGroundTruth, ExpectedFinding, GroundTruth, MaterialRow
from .workbook import (
    DEFAULT_GROUND_TRUTH_PATH,
    GROUND_TRUTH_PATH_ENV,
    QUANTITY_COLUMNS,
    GroundTruthFileContent,
    load_ground_truth,
    parse_ground_truth_rows,
    resolve_ground_truth_path,
)
from .workbook_file import (
    XLSX_MEDIA_TYPE,
    GroundTruthFile,
    GroundTruthStatus,
    GroundTruthVersion,
)

__all__ = [
    "DEFAULT_GROUND_TRUTH_PATH",
    "GROUND_TRUTH_PATH_ENV",
    "MAX_UPLOAD_BYTES",
    "QUANTITY_COLUMNS",
    "XLSX_MEDIA_TYPE",
    "DocumentGroundTruth",
    "ExpectedFinding",
    "GroundTruth",
    "GroundTruthFile",
    "GroundTruthFileContent",
    "GroundTruthStatus",
    "GroundTruthVersion",
    "MaterialRow",
    "load_ground_truth",
    "parse_ground_truth_rows",
    "read_ground_truth_file",
    "resolve_ground_truth_path",
]
