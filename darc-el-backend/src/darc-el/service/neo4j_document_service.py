from __future__ import annotations

import os
from typing import Any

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
                "doi": row.get("doi"),
                "rendition": row.get("rendition"),
                "page": row.get("page"),
                "chunk_index": int(row.get("chunk_index") or 0),
                "text": row.get("text") or "",
                "score": float(row.get("score") or 0.0),
            }
            for row in result
        ]

    def _create_driver(self):
        from neo4j import GraphDatabase

        return GraphDatabase.driver(self.uri, auth=(self.user, self.password))
