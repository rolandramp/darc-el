"""Ground Truth: the hand-made expected values (GLOSSARY.md).

The expected values per Document and Property (`models`), what the rows of a file mean
(`workbook`), reading an `.xlsx` or `.csv` import file (`file_reader`) and writing one
(`file_writer`), and what importing one does and where the result is kept (`store`, `neo4j_store`). It imports no other slice. Its HTTP routes
are in `ground_truth.routes`.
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
from .workbook import QUANTITY_COLUMNS, GroundTruthFileContent, parse_ground_truth_rows

__all__ = [
    "MAX_UPLOAD_BYTES",
    "QUANTITY_COLUMNS",
    "DocumentGroundTruth",
    "ExpectedFinding",
    "GroundTruth",
    "GroundTruthFileContent",
    "GroundTruthStore",
    "ImportConflict",
    "ImportResult",
    "InMemoryGroundTruthStore",
    "MaterialRow",
    "Neo4jGroundTruthStore",
    "StoredGroundTruth",
    "parse_ground_truth_rows",
    "read_ground_truth_file",
]
