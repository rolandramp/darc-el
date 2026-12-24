"""Neo4j storage for the versioned Prompt Sets.

(:PromptSet {property})-[:HAS_VERSION]->(:PromptSetVersion {property, number, text, ...})

Versions are immutable and numbered per Property without gaps. A save or an import takes a
write lock on its Property's PromptSet node before it reads what is stored, so they queue up;
the (property, number) uniqueness constraint (infra.neo4j.CONSTRAINTS) is the backstop.

Seeding is lazy: the first call in a process seeds every Property without a version from
its file in the seed folder (config/prompts, in the image through `COPY config`). It never
runs at startup, so the backend starts with Neo4j down; after that the files are not read
again for a Property that has a version. An import does not count as such a call.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from infra.errors import ServiceUnavailable, Unavailable
from infra.neo4j import Neo4jConnection
from vocabulary import Property

from .prompt_sets import (
    ImportResult,
    PromptSet,
    PromptSetNotFound,
    PromptSetVersion,
    SaveResult,
    check_base_version,
    new_version,
    parse_prompt_set,
    plan_import,
    prepare_save,
    read_seed,
)

# Where the image keeps the seed files (COPY config).
SEED_DIR = Path("/app/config/prompts")

# (database, seed folder) pairs already seeded by this process, like infra.neo4j's schema.
_seeded: set[tuple[str, str]] = set()


def reset_seeded() -> None:
    """Forget which databases this process seeded, as a restart would."""
    _seeded.clear()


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


_LOCK = """
MERGE (s:PromptSet {property: $property})
SET s._lock = true
REMOVE s._lock
WITH s
"""

_LOCK_AND_READ_LATEST = f"""{_LOCK}
OPTIONAL MATCH (s)-[:HAS_VERSION]->(v:PromptSetVersion)
WITH v ORDER BY v.number DESC LIMIT 1
RETURN properties(v) AS latest
"""

_LOCK_AND_READ_TEXTS = f"""{_LOCK}
MATCH (s)-[:HAS_VERSION]->(v:PromptSetVersion)
RETURN v.number AS number, v.text AS text
"""

_CREATE_VERSION = """
MATCH (s:PromptSet {property: $node.property})
CREATE (s)-[:HAS_VERSION]->(v:PromptSetVersion)
SET v = $node
"""


# MERGE under the PromptSet.property constraint and the write lock make concurrent seeders,
# in any process, create the first version once; a Property with a version is left alone.
_SEED_VERSION = f"""{_LOCK}
WHERE NOT (s)-[:HAS_VERSION]->(:PromptSetVersion)
CREATE (s)-[:HAS_VERSION]->(v:PromptSetVersion)
SET v = $node
"""


class Neo4jPromptSetRepository:
    """The PromptSetRepository on Neo4j. Neo4j out of reach → ServiceUnavailable (503), any
    other Neo4j failure → Unavailable (502).

    seed_dir is the folder of `<property>.yaml` seed files; None turns seeding off.
    """

    def __init__(self, connection: Neo4jConnection, seed_dir: str | Path | None = SEED_DIR) -> None:
        self.connection = connection
        self.seed_dir = None if seed_dir is None else Path(seed_dir)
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
        """Neo4j out of reach → ServiceUnavailable (503); any other failure of the driver or
        the database → Unavailable (502). The block's own errors (an invalid text, a
        conflict) pass through."""
        from neo4j.exceptions import DatabaseUnavailable, DriverError, Neo4jError, SessionExpired
        from neo4j.exceptions import ServiceUnavailable as Neo4jUnavailable

        try:
            yield
        except (Neo4jUnavailable, SessionExpired, DatabaseUnavailable) as exc:
            raise ServiceUnavailable(f"Neo4j cannot be reached: {exc}") from exc
        except (DriverError, Neo4jError) as exc:
            raise Unavailable(f"Neo4j failed: {exc}") from exc

    def _read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        self.ensure_seeded()
        with self._reachable(), self._session() as session:
            return session.execute_read(lambda tx: tx.run(query, **params).data())

    def ensure_seeded(self) -> None:
        """Seed every Property without a version from its seed file, once per process per
        database. A missing or invalid file leaves that Property without a Prompt Set."""
        if self.seed_dir is None:
            return
        key = (self.connection.uri, str(self.seed_dir.resolve()))
        if key in _seeded:
            return
        with self._reachable(), self._session() as session:
            rows = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (s:PromptSet)-[:HAS_VERSION]->(:PromptSetVersion) "
                    "RETURN DISTINCT s.property AS property"
                ).data()
            )
            stored = {row["property"] for row in rows}
            for prop in Property:
                if prop.value in stored:
                    continue
                seed = read_seed(self.seed_dir, prop)
                if seed is not None:
                    node = version_to_node(seed)
                    session.execute_write(
                        lambda tx, node=node: tx.run(
                            _SEED_VERSION, property=node["property"], node=node
                        ).consume()
                    )
        _seeded.add(key)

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
            raise PromptSetNotFound(prop)
        return node_to_version(rows[0]["v"])

    def history(self, prop: Property) -> list[PromptSetVersion]:
        rows = self._read(
            "MATCH (v:PromptSetVersion {property: $property}) "
            "RETURN properties(v) AS v ORDER BY v.number DESC",
            property=prop.value,
        )
        return [node_to_version(row["v"]) for row in rows]

    def all_versions(self) -> list[PromptSetVersion]:
        rows = self._read(
            "MATCH (v:PromptSetVersion) RETURN v.property AS property, properties(v) AS v "
            "ORDER BY v.number"
        )
        return [
            node_to_version(row["v"])
            for prop in Property
            for row in rows
            if row["property"] == prop.value
        ]

    def get(self, prop: Property, number: int) -> PromptSetVersion:
        rows = self._read(
            "MATCH (v:PromptSetVersion {property: $property, number: $number}) "
            "RETURN properties(v) AS v",
            property=prop.value,
            number=number,
        )
        if not rows:
            raise PromptSetNotFound(prop, number)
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
        self.ensure_seeded()

        def write(tx: Any) -> SaveResult:
            return _write_version(tx, prop, text, prompt_set, note, base_version)

        with self._reachable(), self._session() as session:
            return session.execute_write(write)

    def save_many(
        self, texts: Mapping[Property, str], *, note: str | None = None
    ) -> list[SaveResult]:
        # Every text is checked before anything is written.
        prepared = {prop: prepare_save(prop, text) for prop, text in texts.items()}
        self.ensure_seeded()

        def write(tx: Any) -> list[SaveResult]:
            return [
                _write_version(tx, prop, text, prompt_set, note, None)
                for prop, (text, prompt_set) in prepared.items()
            ]

        with self._reachable(), self._session() as session:
            return session.execute_write(write)

    def import_versions(self, versions: Iterable[PromptSetVersion]) -> list[ImportResult]:
        versions = list(versions)
        given = {version.property for version in versions}

        def write(tx: Any) -> list[ImportResult]:
            # Every Property is locked, in Property order, before anything is compared.
            stored = {
                prop: {
                    row["number"]: row["text"]
                    for row in tx.run(_LOCK_AND_READ_TEXTS, property=prop.value)
                }
                for prop in Property
                if prop in given
            }
            to_add, results = plan_import(stored, versions)
            for version in to_add:
                tx.run(_CREATE_VERSION, node=version_to_node(version)).consume()
            return results

        with self._reachable(), self._session() as session:
            return session.execute_write(write)


def _write_version(
    tx: Any,
    prop: Property,
    text: str,
    prompt_set: PromptSet,
    note: str | None,
    base_version: int | None,
) -> SaveResult:
    """In tx: lock the Property, then store text as its next version unless it is the latest."""
    record = tx.run(_LOCK_AND_READ_LATEST, property=prop.value).single()
    previous = node_to_version(record["latest"]) if record["latest"] else None
    check_base_version(prop, previous.number if previous else None, base_version)
    if previous is not None and previous.text == text:
        return SaveResult(version=previous, created=False, previous=previous)
    number = previous.number + 1 if previous else 1
    version = new_version(prop, number, text, prompt_set, note)
    tx.run(_CREATE_VERSION, node=version_to_node(version)).consume()
    return SaveResult(version=version, created=True, previous=previous)
