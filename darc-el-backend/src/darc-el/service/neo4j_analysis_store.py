"""Neo4j storage for Analysis Runs and Property Findings.

(:Document)-[:HAS_FINDING]->(:PropertyFinding {key})<-[:INCLUDES]-(:AnalysisRun {id})

A Finding is shared by every run with the same inputs (see core.property_analysis.finding_key).
Until Documents are keyed by DOI (docs/adr/0001, Phase 3), the Document is found by the
same key as uploads use (file_name + source_type "pdf") and gets a `doi` property.
"""

from __future__ import annotations

import json
from typing import Any

from core.property_analysis import AnalysisRun, StoredFinding
from service.neo4j_document_service import Neo4jDocumentService

_CONSTRAINTS = (
    "CREATE CONSTRAINT property_finding_key IF NOT EXISTS "
    "FOR (f:PropertyFinding) REQUIRE f.key IS UNIQUE",
    "CREATE CONSTRAINT analysis_run_id IF NOT EXISTS FOR (r:AnalysisRun) REQUIRE r.id IS UNIQUE",
)

# PropertyFinding fields stored as plain node properties; the rest go in as JSON.
_FINDING_SCALARS = (
    "key",
    "doi",
    "file_name",
    "property",
    "method",
    "rendition",
    "model",
    "prompt_version",
    "reported",
    "verified",
    "pages_asked",
    "pages_failed",
    "duration_s",
    "created_at",
)


def finding_to_node(finding: StoredFinding) -> dict[str, Any]:
    data = finding.model_dump(mode="json")
    node = {name: data[name] for name in _FINDING_SCALARS}
    node["values_json"] = json.dumps(data["values"], ensure_ascii=False)
    node["statement_json"] = json.dumps(data["statement"], ensure_ascii=False)
    return node


def node_to_finding(node: dict[str, Any]) -> StoredFinding:
    data = {name: node.get(name) for name in _FINDING_SCALARS if name != "verified"}
    data["values"] = json.loads(node.get("values_json") or "[]")
    data["statement"] = json.loads(node.get("statement_json") or "null")
    return StoredFinding.model_validate(data)


def run_to_node(run: AnalysisRun) -> dict[str, Any]:
    data = run.model_dump(mode="json")
    return {
        "id": data["id"],
        "method": data["method"],
        "rendition": data["rendition"],
        "model": data["model"],
        "properties": data["properties"],
        "dois": data["dois"],
        "state": data["state"],
        "message": data["message"],
        "started_at": data["started_at"],
        "finished_at": data["finished_at"],
        "prompt_versions_json": json.dumps(data["prompt_versions"]),
        "outcomes_json": json.dumps(data["outcomes"], ensure_ascii=False),
    }


def node_to_run(node: dict[str, Any]) -> AnalysisRun:
    data = {
        name: node.get(name)
        for name in (
            "id",
            "method",
            "rendition",
            "model",
            "properties",
            "dois",
            "state",
            "message",
            "started_at",
            "finished_at",
        )
    }
    data["properties"] = list(data["properties"] or [])
    data["dois"] = list(data["dois"] or [])
    data["prompt_versions"] = json.loads(node.get("prompt_versions_json") or "{}")
    data["outcomes"] = json.loads(node.get("outcomes_json") or "[]")
    return AnalysisRun.model_validate(data)


class Neo4jAnalysisStore:
    def __init__(self, connection: Neo4jDocumentService | None = None) -> None:
        # Reuses the document service's connection settings (NEO4J_URI/USER/PASS).
        self.connection = connection or Neo4jDocumentService()
        self._driver = None
        self._constraints_ready = False

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def _session(self):
        if self._driver is None:
            self._driver = self.connection._create_driver()
        session = self._driver.session()
        if not self._constraints_ready:
            for statement in _CONSTRAINTS:
                session.run(statement).consume()
            self._constraints_ready = True
        return session

    def save_run(self, run: AnalysisRun) -> None:
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    "MERGE (r:AnalysisRun {id: $node.id}) SET r += $node", node=run_to_node(run)
                ).consume()
            )

    def get_finding(self, key: str) -> StoredFinding | None:
        with self._session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (f:PropertyFinding {key: $key}) RETURN properties(f) AS f", key=key
                ).single()
            )
        return node_to_finding(record["f"]) if record else None

    def save_finding(self, run_id: str, finding: StoredFinding) -> None:
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MERGE (d:Document {file_name: $file_name, source_type: 'pdf'})
                    ON CREATE SET d.updated_at = datetime()
                    SET d.doi = $doi
                    MERGE (f:PropertyFinding {key: $node.key})
                    SET f = $node
                    MERGE (d)-[:HAS_FINDING]->(f)
                    WITH f
                    MATCH (r:AnalysisRun {id: $run_id})
                    MERGE (r)-[:INCLUDES]->(f)
                    """,
                    node=finding_to_node(finding),
                    doi=finding.doi,
                    file_name=finding.file_name or pdf_file_name(finding.doi),
                    run_id=run_id,
                ).consume()
            )

    def include_finding(self, run_id: str, key: str) -> None:
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MATCH (r:AnalysisRun {id: $run_id}), (f:PropertyFinding {key: $key})
                    MERGE (r)-[:INCLUDES]->(f)
                    """,
                    run_id=run_id,
                    key=key,
                ).consume()
            )

    def list_runs(self) -> list[AnalysisRun]:
        with self._session() as session:
            rows = session.execute_read(
                lambda tx: [
                    record["r"]
                    for record in tx.run(
                        "MATCH (r:AnalysisRun) RETURN properties(r) AS r ORDER BY r.started_at DESC"
                    )
                ]
            )
        return [node_to_run(row) for row in rows]

    def get_run(self, run_id: str) -> AnalysisRun | None:
        with self._session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (r:AnalysisRun {id: $id}) RETURN properties(r) AS r", id=run_id
                ).single()
            )
        return node_to_run(record["r"]) if record else None

    def run_findings(self, run_id: str) -> list[StoredFinding]:
        with self._session() as session:
            rows = session.execute_read(
                lambda tx: [
                    record["f"]
                    for record in tx.run(
                        """
                        MATCH (:AnalysisRun {id: $id})-[:INCLUDES]->(f:PropertyFinding)
                        RETURN properties(f) AS f ORDER BY f.doi, f.property
                        """,
                        id=run_id,
                    )
                ]
            )
        return [node_to_finding(row) for row in rows]


def pdf_file_name(doi: str) -> str:
    """Fallback PDF name for a DOI (first '/' -> '_'); the real name keeps the DOI's case."""
    return doi.replace("/", "_", 1) + ".pdf"
