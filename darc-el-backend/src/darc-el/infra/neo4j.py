"""The Neo4j connection: its settings, driver creation and schema setup.

The schema is applied idempotently:
- every Document that has a DOI is unique by it;
- every DocumentChunk says which Rendition it was cut from and which Chunk set it belongs to;
- Chunks and Indexing outcomes written before there were Chunk sets join the set of the only
  Chunk version used until then and its embedding model (assumed: it was never recorded);
- the vector index over Chunks, which nothing searched, is dropped;
- Documents written before this schema get their DOI from their file name;
- what the old POST /upload wrote (Chunks of its own parse, tagged `upload`, metadata
  nodes, the parsed text) is removed, and so are Documents left with no DOI and
  nothing attached.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

from infra.doi import doi_from_file_stem
from pydantic import BaseModel, Field, model_validator

DEFAULT_URI = "bolt://darc-el-neo4j-kg:7687"
DEFAULT_USER = "neo4j"


class Neo4jConnection(BaseModel):
    """Connection settings, from arguments or else NEO4J_URI, NEO4J_USER and NEO4J_PASS.

    `doi_overrides` are the Workspace's, used when the schema setup gives legacy Documents
    their DOI. Raises a ValueError (pydantic's ValidationError) without a password.
    """

    uri: str = DEFAULT_URI
    user: str = DEFAULT_USER
    password: str = ""
    doi_overrides: dict[str, str] = Field(default_factory=dict)
    apply_schema: bool = Field(
        default=True, description="Off for commands that write nothing: the schema stays as it is."
    )

    @model_validator(mode="before")
    @classmethod
    def apply_defaults_from_env(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        uri = str(data.get("uri") or os.getenv("NEO4J_URI", DEFAULT_URI)).strip() or DEFAULT_URI
        user = str(data.get("user") or os.getenv("NEO4J_USER", DEFAULT_USER)).strip()
        password = str(data.get("password") or os.getenv("NEO4J_PASS", "")).strip()
        return {
            **data,
            "uri": uri,
            "user": user or DEFAULT_USER,
            "password": password,
        }

    @model_validator(mode="after")
    def validate_password(self) -> Neo4jConnection:
        if not self.password:
            raise ValueError("Missing Neo4j password")
        return self

    def create_driver(self) -> Any:
        from neo4j import GraphDatabase

        return GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def ensure_schema(self, session: Any) -> None:
        if self.apply_schema:
            ensure_schema(session, self.uri, self.doi_overrides)


# -- schema ---------------------------------------------------------------------------------------

UPLOAD_RENDITION = "upload"

# Remove what the retired POST /upload ingest path wrote.
UPLOAD_CLEANUP = (
    "MATCH (c:DocumentChunk) WHERE c.rendition IS NULL OR c.rendition = $upload DETACH DELETE c",
    "MATCH (m:DocumentMetadata) DETACH DELETE m",
    "MATCH (d:Document) WHERE d.text IS NOT NULL OR d.parser_name IS NOT NULL "
    "REMOVE d.text, d.parser_name, d.content_type, d.source_type",
    # Also the Documents an earlier DELETE /documents/{doi} left without relationships.
    "MATCH (d:Document) WHERE NOT (d)--() DELETE d",
)

# The Chunk set of everything indexed before there were sets: the version `window-1200-150` with
# the embedding model of that time. Fixed values, whatever the config says now; infra imports no
# slice, so a test checks that they are what `indexing.ChunkSet` gives.
LEGACY_CHUNK_SET = {
    "chunk_set": "b9c0bdc1e5a2cbf01fcc417b",
    "chunk_version": "window-1200-150",
    "chunk_values_json": (
        '{"cutter": "window", "revision": 1, "size": 1200, "overlap": 150, '
        '"cleanup": false, "context": false}'
    ),
    "embedding_model": "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0",
}

# After UPLOAD_CLEANUP, so that only Rendition Chunks are left.
CHUNK_SET_MIGRATION = (
    "DROP INDEX document_chunk_embedding IF EXISTS",
    "MATCH (c:DocumentChunk) WHERE c.chunk_set IS NULL SET c.chunk_set = $chunk_set",
    "MATCH (i:RenditionIndex) WHERE i.chunk_set IS NULL "
    "SET i.chunk_set = $chunk_set, i.chunk_version = $chunk_version, "
    "i.chunk_values_json = $chunk_values_json, i.embedding_model = $embedding_model",
)

CONSTRAINTS = (
    "CREATE CONSTRAINT document_doi IF NOT EXISTS FOR (d:Document) REQUIRE d.doi IS UNIQUE",
    "CREATE CONSTRAINT property_finding_key IF NOT EXISTS "
    "FOR (f:PropertyFinding) REQUIRE f.key IS UNIQUE",
    "CREATE CONSTRAINT analysis_run_id IF NOT EXISTS FOR (r:AnalysisRun) REQUIRE r.id IS UNIQUE",
    "CREATE CONSTRAINT prompt_set_property IF NOT EXISTS "
    "FOR (s:PromptSet) REQUIRE s.property IS UNIQUE",
    # Versions are numbered per Property; this is what keeps two concurrent saves apart.
    "CREATE CONSTRAINT prompt_set_version_number IF NOT EXISTS "
    "FOR (v:PromptSetVersion) REQUIRE (v.property, v.number) IS UNIQUE",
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
        for statement in UPLOAD_CLEANUP:
            session.run(statement, upload=UPLOAD_RENDITION).consume()
        for statement in CHUNK_SET_MIGRATION:
            session.run(statement, **LEGACY_CHUNK_SET).consume()
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        _applied.add(database_key)


def reset_applied() -> None:
    """For tests: forget which databases were migrated."""
    with _lock:
        _applied.clear()
