"""Neo4j storage for the versioned Prompt Sets.

(:PromptSet {property})-[:HAS_VERSION]->(:PromptSetVersion {property, number, text, ...})

Versions are immutable and numbered per Property without gaps. A save takes a write lock on
its Property's PromptSet node before it reads the latest number, so concurrent saves queue up;
the (property, number) uniqueness constraint (infra.neo4j.CONSTRAINTS) is the backstop.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from infra.errors import ServiceUnavailable
from infra.neo4j import Neo4jConnection
from vocabulary import Property

from .prompt_sets import (
    PromptSetVersion,
    SaveResult,
    check_base_version,
    new_version,
    not_found,
    parse_prompt_set,
    prepare_save,
)

_STORED = ("property", "number", "text", "fingerprint", "created_at", "note")


def version_to_node(version: PromptSetVersion) -> dict[str, Any]:
    data = version.model_dump(mode="json", include=set(_STORED))
    return {name: data[name] for name in _STORED}


def node_to_version(node: dict[str, Any]) -> PromptSetVersion:
    prop = Property(node["property"])
    return PromptSetVersion(
        property=prop,
        number=node["number"],
        text=node["text"],
        fingerprint=node["fingerprint"],
        created_at=node["created_at"],
        note=node.get("note"),
        prompt_set=parse_prompt_set(node["text"], prop),
    )


_LOCK_AND_READ_LATEST = """
MERGE (s:PromptSet {property: $property})
SET s._lock = true
REMOVE s._lock
WITH s
OPTIONAL MATCH (s)-[:HAS_VERSION]->(v:PromptSetVersion)
WITH v ORDER BY v.number DESC LIMIT 1
RETURN properties(v) AS latest
"""

_CREATE_VERSION = """
MATCH (s:PromptSet {property: $node.property})
CREATE (s)-[:HAS_VERSION]->(v:PromptSetVersion)
SET v = $node
"""


class Neo4jPromptSetRepository:
    """The PromptSetRepository on Neo4j. Neo4j out of reach → ServiceUnavailable (503)."""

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

    @contextmanager
    def _reachable(self) -> Iterator[None]:
        from neo4j.exceptions import ServiceUnavailable as Neo4jUnavailable
        from neo4j.exceptions import SessionExpired

        try:
            yield
        except (Neo4jUnavailable, SessionExpired) as exc:
            raise ServiceUnavailable(f"Neo4j cannot be reached: {exc}") from exc

    def _read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._reachable(), self._session() as session:
            return session.execute_read(lambda tx: tx.run(query, **params).data())

    def ensure_seeded(self) -> None:
        """Seeding from config/prompts comes with issue 02."""

    def list_latest(self) -> list[PromptSetVersion]:
        rows = self._read(
            """
            MATCH (v:PromptSetVersion)
            WITH v.property AS property, max(v.number) AS number
            MATCH (v:PromptSetVersion {property: property, number: number})
            RETURN properties(v) AS v
            """
        )
        by_property = {row["v"]["property"]: row["v"] for row in rows}
        return [node_to_version(by_property[p.value]) for p in Property if p.value in by_property]

    def latest(self, prop: Property) -> PromptSetVersion:
        rows = self._read(
            "MATCH (v:PromptSetVersion {property: $property}) "
            "RETURN properties(v) AS v ORDER BY v.number DESC LIMIT 1",
            property=prop.value,
        )
        if not rows:
            raise not_found(prop)
        return node_to_version(rows[0]["v"])

    def history(self, prop: Property) -> list[PromptSetVersion]:
        rows = self._read(
            "MATCH (v:PromptSetVersion {property: $property}) "
            "RETURN properties(v) AS v ORDER BY v.number DESC",
            property=prop.value,
        )
        return [node_to_version(row["v"]) for row in rows]

    def get(self, prop: Property, number: int) -> PromptSetVersion:
        rows = self._read(
            "MATCH (v:PromptSetVersion {property: $property, number: $number}) "
            "RETURN properties(v) AS v",
            property=prop.value,
            number=number,
        )
        if not rows:
            raise not_found(prop, number)
        return node_to_version(rows[0]["v"])

    def save(
        self,
        prop: Property,
        text: str,
        *,
        base_version: int | None = None,
        note: str | None = None,
    ) -> SaveResult:
        text, prompt_set = prepare_save(prop, text)

        def write(tx: Any) -> SaveResult:
            record = tx.run(_LOCK_AND_READ_LATEST, property=prop.value).single()
            previous = node_to_version(record["latest"]) if record["latest"] else None
            check_base_version(prop, previous.number if previous else None, base_version)
            if previous is not None and previous.text == text:
                return SaveResult(version=previous, created=False, previous=previous)
            number = previous.number + 1 if previous else 1
            version = new_version(prop, number, text, prompt_set, note)
            tx.run(_CREATE_VERSION, node=version_to_node(version)).consume()
            return SaveResult(version=version, created=True, previous=previous)

        with self._reachable(), self._session() as session:
            return session.execute_write(write)
