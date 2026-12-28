"""Neo4j storage for the Ground Truth.

(:Document {doi})-[:HAS_GROUND_TRUTH]->(:GroundTruth {doi, covered_properties, rows_json, ...})

An import takes a write lock on the Document nodes of its file, in DOI order, before it reads
what is stored, so imports of the same Documents queue up and cannot block each other; the
uniqueness constraint on GroundTruth.doi (infra.neo4j.CONSTRAINTS) is the backstop. A Document
can have Ground Truth without a PDF, so an import creates the Document nodes that are missing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from infra.clock import utc_now
from infra.doi import normalize_doi
from infra.errors import NotFound, Unavailable
from infra.neo4j import Neo4jConnection, Neo4jStore, lock_document, reachable
from vocabulary import Property

from .store import ImportResult, StoredGroundTruth, documents_to_store, plan_import
from .workbook import GroundTruthFileContent


def stored_to_node(stored: StoredGroundTruth) -> dict[str, Any]:
    truth = stored.ground_truth
    return {
        "doi": stored.doi,
        "covered_properties": [p.value for p in Property if p in truth.covered_properties],
        "rows_json": json.dumps(
            [row.model_dump(mode="json") for row in truth.materials], ensure_ascii=False
        ),
        "source_file": stored.source_file,
        "imported_at": stored.imported_at,
    }


def node_to_stored(node: dict[str, Any]) -> StoredGroundTruth:
    """Unavailable, naming the DOI, for a node that something else than an import changed."""
    try:
        return StoredGroundTruth.model_validate(
            {
                "doi": node["doi"],
                "ground_truth": {
                    "covered_properties": node["covered_properties"],
                    "materials": json.loads(node["rows_json"]),
                },
                "source_file": node["source_file"],
                "imported_at": node["imported_at"],
            }
        )
    except (KeyError, TypeError, ValueError) as exc:
        doi = node.get("doi")
        raise Unavailable(
            f"The stored Ground Truth of {doi} is damaged: delete it (DELETE /ground-truth/{doi}) "
            "and import its file again"
        ) from exc


_READ = """
MATCH (g:GroundTruth)
RETURN properties(g) AS g ORDER BY g.doi
"""

_WRITE = """
UNWIND $nodes AS node
MATCH (d:Document {doi: node.doi})
MERGE (g:GroundTruth {doi: node.doi})
SET g = node
MERGE (d)-[:HAS_GROUND_TRUTH]->(g)
"""

_DELETE = "MATCH (g:GroundTruth) WHERE g.doi IN $dois DETACH DELETE g"


class Neo4jGroundTruthStore(Neo4jStore):
    """The GroundTruthStore on Neo4j. Neo4j out of reach → ServiceUnavailable (503), any other
    Neo4j failure → Unavailable (502)."""

    def __init__(self, connection: Neo4jConnection, now: Callable[[], str] = utc_now) -> None:
        super().__init__(connection)
        self._now = now

    def read_all(self) -> list[StoredGroundTruth]:
        # Not execute_read: that tries again for 30 s when Neo4j is out of reach, and every
        # Document list and every start of a run would wait for it.
        with reachable(), self._session() as session:
            return _read(session)

    def import_file(
        self, content: GroundTruthFileContent, *, replace: bool = False
    ) -> ImportResult:
        imported_at = self._now()

        def write(tx: Any) -> ImportResult:
            _lock(tx, content.ground_truth.documents)
            stored = {found.doi: found for found in _read(tx)}
            result = plan_import(stored, content, replace=replace)
            to_store = documents_to_store(result, content, imported_at)
            tx.run(_WRITE, nodes=[stored_to_node(stored) for stored in to_store]).consume()
            return result

        with reachable(), self._session() as session:
            return session.execute_write(write)

    def delete(self, doi: str) -> None:
        doi = normalize_doi(doi)

        def write(tx: Any) -> None:
            _lock(tx, [doi])
            if not _delete(tx, [doi]):
                raise NotFound(f"No Ground Truth for {doi}")

        with reachable(), self._session() as session:
            session.execute_write(write)

    def delete_all(self) -> int:
        def write(tx: Any) -> int:
            dois = tx.run("MATCH (g:GroundTruth) RETURN g.doi AS doi").value("doi")
            _lock(tx, dois)
            deleted = _delete(tx, dois)
            if not deleted:
                raise NotFound("There is no Ground Truth to delete")
            return deleted

        with reachable(), self._session() as session:
            return session.execute_write(write)


def _lock(tx: Any, dois: Iterable[str]) -> None:
    """Lock the Document nodes until tx ends, one by one in DOI order; creates missing ones."""
    for doi in sorted(dois):
        # Again after a MERGE too: it may have met a node that another transaction deletes.
        while not lock_document(tx, doi):
            tx.run("MERGE (:Document {doi: $doi})", doi=doi).consume()


def _delete(tx: Any, dois: list[str]) -> int:
    """Delete the Ground Truth of these Documents, which are locked, and the Document nodes
    that this leaves without any relationship; how many had Ground Truth."""
    deleted = tx.run(_DELETE, dois=dois).consume().counters.nodes_deleted
    tx.run("MATCH (d:Document) WHERE d.doi IN $dois AND NOT (d)--() DELETE d", dois=dois).consume()
    return deleted


def _read(runner: Any) -> list[StoredGroundTruth]:
    """`runner` is a transaction or a session."""
    return [node_to_stored(row["g"]) for row in runner.run(_READ)]
