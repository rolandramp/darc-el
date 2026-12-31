"""The Neo4j connection: its settings and driver creation, what the stores on it share, its failures
as the backend's own errors, and the uniqueness constraints."""

from __future__ import annotations

import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

# Here, not in the functions that use it: requests that load the driver at the same time can see it
# half loaded and fail.
from neo4j import GraphDatabase
from neo4j.exceptions import DatabaseUnavailable, DriverError, Neo4jError, SessionExpired
from neo4j.exceptions import ServiceUnavailable as Neo4jUnavailable
from pydantic import BaseModel, Field, model_validator

from .errors import ServiceUnavailable, Unavailable

DEFAULT_URI = "bolt://darc-el-neo4j-kg:7687"
DEFAULT_USER = "neo4j"
# Seconds to get a working connection. The driver's 60 outlast the UI, which waits 20 s, when
# Neo4j accepts connections but does not answer.
CONNECTION_TIMEOUT = 5.0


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
        return GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
            connection_acquisition_timeout=CONNECTION_TIMEOUT,
        )

    def ensure_schema(self, session: Any) -> None:
        if self.apply_schema:
            ensure_schema(session, self.uri)


class Neo4jStore:
    """What every store on Neo4j shares: one driver, opened on first use and closed by `close`,
    and the constraints, applied before its first session is used."""

    def __init__(self, connection: Neo4jConnection) -> None:
        self.connection = connection
        self._driver = None
        self._schema_ready = False

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def _session(self):
        if self._driver is None:
            self._driver = self.connection.create_driver()
        session = self._driver.session()
        if not self._schema_ready:
            try:
                self.connection.ensure_schema(session)
            except BaseException:
                session.close()
                raise
            self._schema_ready = True
        return session


def lock_document(tx: Any, doi: str) -> bool:
    """Keep other transactions from changing or deleting the Document node until tx ends;
    whether there is one. Call it before a MERGE of the node: without it, a MERGE that waits for
    a transaction that deletes the node goes on with the deleted one and fails or loses its
    writes. It creates no node, so that the MERGE's ON CREATE still applies."""
    tx.run("MATCH (d:Document {doi: $doi}) SET d._lock = true REMOVE d._lock", doi=doi).consume()
    # Asked again: the lock may have waited for a transaction that deleted the node.
    return tx.run("MATCH (d:Document {doi: $doi}) RETURN d.doi", doi=doi).single() is not None


@contextmanager
def reachable() -> Generator[None]:
    """Neo4j out of reach → ServiceUnavailable (503); any other failure of the driver or
    the database → Unavailable (502). The block's own errors (an invalid text, a
    conflict) pass through."""
    try:
        yield
    except (Neo4jUnavailable, SessionExpired, DatabaseUnavailable) as exc:
        raise ServiceUnavailable(f"Neo4j cannot be reached: {exc}") from exc
    except (DriverError, Neo4jError) as exc:
        raise Unavailable(f"Neo4j failed: {exc}") from exc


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
    # One per Document; keeps two concurrent Ground Truth Imports apart.
    "CREATE CONSTRAINT ground_truth_doi IF NOT EXISTS FOR (g:GroundTruth) REQUIRE g.doi IS UNIQUE",
)

_applied: set[str] = set()
_lock = threading.Lock()


def ensure_schema(session: Any, database_key: str) -> None:
    """Apply the constraints once per database per process."""
    if database_key in _applied:
        return
    # Outside the lock: requests that wait for a Neo4j that does not answer wait side by side.
    session.run("RETURN 1").consume()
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
