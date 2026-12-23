"""The Neo4j connection: its settings, driver creation and the uniqueness constraints."""

from __future__ import annotations

import os
import threading
from typing import Any

from pydantic import BaseModel, Field, model_validator

DEFAULT_URI = "bolt://darc-el-neo4j-kg:7687"
DEFAULT_USER = "neo4j"


class Neo4jConnection(BaseModel):
    """Connection settings, from arguments or else NEO4J_URI, NEO4J_USER and NEO4J_PASS.

    Raises a ValueError (pydantic's ValidationError) without a password.
    """

    uri: str = DEFAULT_URI
    user: str = DEFAULT_USER
    password: str = ""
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
            ensure_schema(session, self.uri)


# -- schema ---------------------------------------------------------------------------------------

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


def ensure_schema(session: Any, database_key: str) -> None:
    """Apply the constraints once per database per process."""
    with _lock:
        if database_key in _applied:
            return
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        _applied.add(database_key)


def reset_applied() -> None:
    """For tests: forget which databases have the constraints."""
    with _lock:
        _applied.clear()
