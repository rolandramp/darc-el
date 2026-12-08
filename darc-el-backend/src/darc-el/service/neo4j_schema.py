"""Neo4j schema for Documents keyed by DOI (docs/adr/0001), applied idempotently.

- every Document that has a DOI is unique by it;
- every DocumentChunk says which Rendition it was cut from (`upload` for chunks
  made by POST /upload from its own parse);
- Documents written before this schema get their DOI from their file name.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

from core.doi import doi_from_file_stem

UPLOAD_RENDITION = "upload"

CONSTRAINTS = (
    "CREATE CONSTRAINT document_doi IF NOT EXISTS FOR (d:Document) REQUIRE d.doi IS UNIQUE",
    "CREATE CONSTRAINT property_finding_key IF NOT EXISTS "
    "FOR (f:PropertyFinding) REQUIRE f.key IS UNIQUE",
    "CREATE CONSTRAINT analysis_run_id IF NOT EXISTS FOR (r:AnalysisRun) REQUIRE r.id IS UNIQUE",
)

_applied: set[str] = set()
_lock = threading.Lock()


def doi_for_file_name(file_name: str, overrides: Mapping[str, str] | None = None) -> str | None:
    """DOI of a corpus file name such as `10.1039_D3MH02090H.pdf`, or None for other files."""
    try:
        return doi_from_file_stem(PurePath(file_name).stem, overrides)
    except ValueError:
        return None


def ensure_schema(
    session: Any, database_key: str, overrides: Mapping[str, str] | None = None
) -> None:
    """Apply constraints and migrate legacy data once per database per process."""
    with _lock:
        if database_key in _applied:
            return
        session.run(
            "MATCH (c:DocumentChunk) WHERE c.rendition IS NULL SET c.rendition = $upload",
            upload=UPLOAD_RENDITION,
        ).consume()
        legacy = session.run(
            "MATCH (d:Document) WHERE d.doi IS NULL RETURN elementId(d) AS id, d.file_name AS file_name"
        )
        rows = [(record["id"], record["file_name"]) for record in legacy]
        for element_id, file_name in rows:
            doi = doi_for_file_name(file_name or "", overrides)
            if doi is None:
                continue
            # Skip when another Document already holds the DOI: the constraint below
            # would fail, and merging two Documents is a decision for a person.
            session.run(
                """
                MATCH (d:Document) WHERE elementId(d) = $id
                AND NOT EXISTS { MATCH (:Document {doi: $doi}) }
                SET d.doi = $doi
                """,
                id=element_id,
                doi=doi,
            ).consume()
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        _applied.add(database_key)


def reset_applied() -> None:
    """For tests: forget which databases were migrated."""
    with _lock:
        _applied.clear()
