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
            from infra.doi import load_doi_overrides, resolve_doi_overrides_path

            self._doi_overrides = load_doi_overrides(resolve_doi_overrides_path())
        return self._doi_overrides

    def ensure_schema(self, session) -> None:
        from service.neo4j_schema import ensure_schema

        ensure_schema(session, self.uri, self.doi_overrides())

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

    def _create_driver(self):
        from neo4j import GraphDatabase

        return GraphDatabase.driver(self.uri, auth=(self.user, self.password))
