"""Ground Truth: the hand-made expected values (GLOSSARY.md).

The expected values per Document and Property (`models`), what the rows of a file mean and
loading the workbook (`workbook`), reading an `.xlsx` or `.csv` import file (`file_reader`), what
importing one does and where the result is kept (`store`, `neo4j_store`), and the workbook file at
its fixed path with the version it replaced: replace, restore, delete (`workbook_file`). It imports
no other slice. Its HTTP routes are in `ground_truth.routes`.
"""

from __future__ import annotations

from .file_reader import MAX_UPLOAD_BYTES, read_ground_truth_file
from .models import DocumentGroundTruth, ExpectedFinding, GroundTruth, MaterialRow
from .neo4j_store import Neo4jGroundTruthStore
from .store import (
    GroundTruthStore,
    ImportConflict,
    ImportResult,
    InMemoryGroundTruthStore,
    StoredGroundTruth,
)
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
    "GroundTruthStore",
    "GroundTruthVersion",
    "ImportConflict",
    "ImportResult",
    "InMemoryGroundTruthStore",
    "MaterialRow",
    "Neo4jGroundTruthStore",
    "StoredGroundTruth",
    "load_ground_truth",
    "parse_ground_truth_rows",
    "read_ground_truth_file",
    "resolve_ground_truth_path",
]
