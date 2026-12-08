from __future__ import annotations

import json
import os
from typing import Any

from core.document_ingestion import DocumentIngestionRecord
from pydantic import BaseModel, PrivateAttr, model_validator

CHUNK_VECTOR_INDEX = "document_chunk_embedding"


class Neo4jDocumentService(BaseModel):
    uri: str = "bolt://darc-el-neo4j-kg:7687"
    user: str = "neo4j"
    password: str = ""

    @model_validator(mode="before")
    @classmethod
    def apply_defaults_from_env(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        uri = (
            str(data.get("uri") or os.getenv("NEO4J_URI", "bolt://darc-el-neo4j-kg:7687")).strip()
            or "bolt://darc-el-neo4j-kg:7687"
        )
        user = str(data.get("user") or os.getenv("NEO4J_USER", "neo4j")).strip() or "neo4j"
        password = str(data.get("password") or os.getenv("NEO4J_PASS", "")).strip()

        return {
            "uri": uri,
            "user": user,
            "password": password,
        }

    _doi_overrides: dict[str, str] | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def validate_password(self) -> "Neo4jDocumentService":
        if not self.password:
            raise ValueError("Missing Neo4j password")
        return self

    def doi_overrides(self) -> dict[str, str]:
        if self._doi_overrides is None:
            from core.doi import load_doi_overrides, resolve_doi_overrides_path

            self._doi_overrides = load_doi_overrides(resolve_doi_overrides_path())
        return self._doi_overrides

    def ensure_schema(self, session) -> None:
        from service.neo4j_schema import ensure_schema

        ensure_schema(session, self.uri, self.doi_overrides())

    def ingest_documents(self, records: list[DocumentIngestionRecord]) -> list[dict[str, Any]]:
        if not records:
            return []

        dimensions = self._embedding_dimensions(records)
        driver = self._create_driver()
        try:
            with driver.session() as session:
                self.ensure_schema(session)
                if dimensions:
                    session.run(self._vector_index_statement(dimensions)).consume()
                return [session.execute_write(self._write_record, record) for record in records]
        finally:
            driver.close()

    def search_chunks(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        """Return the ``top_k`` chunks closest to ``query_embedding`` (cosine)."""
        driver = self._create_driver()
        try:
            with driver.session() as session:
                if not session.execute_read(self._vector_index_exists):
                    return []
                return session.execute_read(self._query_chunks, query_embedding, top_k)
        finally:
            driver.close()

    @staticmethod
    def _embedding_dimensions(records: list[DocumentIngestionRecord]) -> int:
        dimensions = {
            len(chunk.embedding)
            for record in records
            for chunk in record.chunks
            if chunk.embedding is not None
        }
        if len(dimensions) > 1:
            raise ValueError(f"Chunks carry embeddings of mixed sizes: {sorted(dimensions)}")
        return dimensions.pop() if dimensions else 0

    @staticmethod
    def _vector_index_statement(dimensions: int) -> str:
        # Index names and options cannot be parameters in Cypher; both values
        # here are a module constant and an int, so interpolation is safe.
        # IF NOT EXISTS keeps the first index: switching to a model with other
        # dimensions requires dropping the index and re-embedding every chunk.
        return (
            f"CREATE VECTOR INDEX {CHUNK_VECTOR_INDEX} IF NOT EXISTS "
            "FOR (c:DocumentChunk) ON c.embedding "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {int(dimensions)}, "
            "`vector.similarity_function`: 'cosine'}}"
        )

    @staticmethod
    def _vector_index_exists(tx) -> bool:
        result = tx.run(
            "SHOW VECTOR INDEXES YIELD name WHERE name = $name RETURN count(*) AS n",
            name=CHUNK_VECTOR_INDEX,
        )
        record = result.single()
        return bool(record and record["n"])

    @staticmethod
    def _query_chunks(tx, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        result = tx.run(
            """
            CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
            YIELD node, score
            MATCH (d:Document)-[:HAS_CHUNK]->(node)
            RETURN d.file_name AS file_name,
                   d.source_type AS source_type,
                   d.doi AS doi,
                   node.rendition AS rendition,
                   node.page AS page,
                   node.index AS chunk_index,
                   node.text AS text,
                   score
            ORDER BY score DESC
            """,
            index_name=CHUNK_VECTOR_INDEX,
            top_k=top_k,
            embedding=query_embedding,
        )
        return [
            {
                "file_name": row.get("file_name") or "",
                "source_type": row.get("source_type") or "",
                "doi": row.get("doi"),
                "rendition": row.get("rendition"),
                "page": row.get("page"),
                "chunk_index": int(row.get("chunk_index") or 0),
                "text": row.get("text") or "",
                "score": float(row.get("score") or 0.0),
            }
            for row in result
        ]

    def list_documents(self) -> list[dict[str, Any]]:
        driver = self._create_driver()
        try:
            with driver.session() as session:
                rows = session.execute_read(self._read_documents)
        finally:
            driver.close()
        return rows

    def delete_document(self, file_name: str) -> dict[str, Any]:
        driver = self._create_driver()
        try:
            with driver.session() as session:
                result = session.execute_write(self._delete_documents_by_file_name, file_name)
        finally:
            driver.close()
        return result

    def _create_driver(self):
        from neo4j import GraphDatabase

        return GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def _write_record(self, tx, record: DocumentIngestionRecord) -> dict[str, Any]:
        from service.neo4j_schema import UPLOAD_RENDITION, doi_for_file_name

        metadata_properties = self._sanitize_properties(record.metadata)
        doi = doi_for_file_name(record.file_name, self.doi_overrides())
        # A Document is keyed by its DOI when the file name carries one (docs/adr/0001).
        merge = (
            "MERGE (d:Document {doi: $doi}) SET d.file_name = $file_name, d.source_type = $source_type"
            if doi
            else "MERGE (d:Document {file_name: $file_name, source_type: $source_type})"
        )
        result = tx.run(
            merge
            + """
            SET d.content_type = $content_type,
                d.parser_name = $parser_name,
                d.text = $text,
                d.updated_at = datetime()
            WITH d
            CREATE (m:DocumentMetadata)
            SET m += $metadata
            CREATE (d)-[:HAS_METADATA]->(m)
            WITH d
            UNWIND $chunks AS chunk
              CREATE (c:DocumentChunk)
              SET c.index = chunk.index,
                  c.text = chunk.text,
                  c.embedding = chunk.embedding,
                  c.rendition = $rendition
              CREATE (d)-[:HAS_CHUNK]->(c)
            RETURN d.file_name AS file_name, d.source_type AS source_type, count(*) AS chunk_link_count
            """,
            doi=doi,
            rendition=UPLOAD_RENDITION,
            file_name=record.file_name,
            source_type=record.source_type,
            content_type=record.content_type,
            parser_name=record.parser_name,
            text=record.text,
            metadata=metadata_properties,
            chunks=[
                {"index": chunk.index, "text": chunk.text, "embedding": chunk.embedding}
                for chunk in record.chunks
            ],
        )
        summary = result.single() if hasattr(result, "single") else None
        return {
            "file_name": record.file_name,
            "source_type": record.source_type,
            "status": "completed",
            "chunk_count": len(record.chunks),
            "embedded_chunk_count": sum(
                1 for chunk in record.chunks if chunk.embedding is not None
            ),
            "neo4j": dict(summary) if summary is not None else {},
        }

    def _read_documents(self, tx) -> list[dict[str, Any]]:
        result = tx.run(
            """
            MATCH (d:Document)
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:DocumentChunk)
            WITH d, count(c) AS chunk_count
            OPTIONAL MATCH (d)-[:HAS_METADATA]->(m:DocumentMetadata)
            WITH d, chunk_count, collect(m)[0] AS metadata_node
            RETURN d.file_name AS file_name,
                   d.content_type AS content_type,
                   d.source_type AS source_type,
                   d.parser_name AS parser_name,
                   chunk_count AS chunk_count,
                   toString(d.updated_at) AS updated_at,
                   CASE
                     WHEN metadata_node IS NULL THEN {}
                     ELSE properties(metadata_node)
                   END AS metadata
            ORDER BY d.updated_at DESC
            """
        )

        documents: list[dict[str, Any]] = []
        for row in result:
            metadata = dict(row.get("metadata") or {})
            documents.append(
                {
                    "file_name": row.get("file_name") or "",
                    "content_type": row.get("content_type") or "",
                    "source_type": row.get("source_type") or "",
                    "parser_name": row.get("parser_name") or "",
                    "chunk_count": int(row.get("chunk_count") or 0),
                    "updated_at": row.get("updated_at") or "",
                    "metadata": metadata,
                    "metadata_summary": self._summarize_metadata(metadata),
                }
            )
        return documents

    def _delete_documents_by_file_name(self, tx, file_name: str) -> dict[str, Any]:
        result = tx.run(
            """
            MATCH (d:Document {file_name: $file_name})
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:DocumentChunk)
            OPTIONAL MATCH (d)-[:HAS_METADATA]->(m:DocumentMetadata)
            OPTIONAL MATCH (d)-[:HAS_FINDING]->(f:PropertyFinding)
            WITH collect(DISTINCT d) AS docs,
                 collect(DISTINCT c) AS chunks,
                 collect(DISTINCT m) AS metadata_nodes,
                 collect(DISTINCT f) AS findings
            WITH docs, chunks, metadata_nodes, findings, size(docs) AS deleted_count
            FOREACH (node IN chunks | DETACH DELETE node)
            FOREACH (node IN metadata_nodes | DETACH DELETE node)
            FOREACH (node IN findings | DETACH DELETE node)
            FOREACH (node IN docs | DETACH DELETE node)
            RETURN deleted_count
            """,
            file_name=file_name,
        )
        summary = result.single() if hasattr(result, "single") else None
        deleted_count = int((summary or {}).get("deleted_count") or 0)
        return {
            "deleted": deleted_count > 0,
            "file_name": file_name,
            "deleted_count": deleted_count,
        }

    def _sanitize_properties(self, metadata: dict[str, Any]) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, value in metadata.items():
            sanitized[str(key)] = self._sanitize_value(value)
        return sanitized

    def _sanitize_value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, list):
            if all(isinstance(item, (str, int, float, bool)) or item is None for item in value):
                return value
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _summarize_metadata(self, metadata: dict[str, Any]) -> str:
        if not metadata:
            return ""
        parts: list[str] = []
        for key in sorted(metadata.keys()):
            value = metadata.get(key)
            if value is None:
                continue
            text = str(value)
            if len(text) > 80:
                text = f"{text[:77]}..."
            parts.append(f"{key}={text}")
        return "; ".join(parts)
