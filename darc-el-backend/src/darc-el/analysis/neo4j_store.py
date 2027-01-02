"""Neo4j storage for Analysis Runs and Property Findings.

(:Document)-[:HAS_FINDING]->(:PropertyFinding {key})<-[:INCLUDES]-(:AnalysisRun {id})
(:AnalysisRun)-[:USED_PROMPT {property}]->(:PromptSetVersion {property, number})

A Finding is shared by every run with the same inputs (see analysis.models.finding_key).
Documents are keyed by DOI.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import Any

from infra.neo4j import Neo4jStore, lock_document
from vocabulary import AnalysisMethod, Property, Rendition

from .models import RECORDED_PARAMETERS, AnalysisRun, StoredFinding
from .store import FindingRef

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
    "settings",
    *RECORDED_PARAMETERS,  # one absent on older Findings reads as None
    "text_hash",  # absent on Findings stored before it: reads as None, "no hash"
    "reported",
    "verified",
    "pages_asked",
    "pages_failed",
    "duration_s",
    "created_at",
    "trace_id",  # absent on Findings stored before Trace ids: reads as None
    "own_trace",
)


def finding_to_node(finding: StoredFinding) -> dict[str, Any]:
    data = finding.model_dump(mode="json")
    node = {name: data[name] for name in _FINDING_SCALARS}
    node["shown_text"] = finding.shown_text  # left out of every dump
    node["values_json"] = json.dumps(data["values"], ensure_ascii=False)
    node["statement_json"] = json.dumps(data["statement"], ensure_ascii=False)
    return node


def node_to_finding(node: dict[str, Any]) -> StoredFinding:
    data = {name: node.get(name) for name in _FINDING_SCALARS if name != "verified"}
    data["settings"] = data.get("settings") or ""  # Findings stored before Phase 3
    data["own_trace"] = bool(node.get("own_trace"))  # older Findings shared their Document's Trace
    data["shown_text"] = node.get("shown_text")  # absent on Findings stored before it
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
        "settings": data["settings"],
        "chunk_version": data["chunk_version"],
        "keyword_search": data["keyword_search"],
        **{name: data[name] for name in RECORDED_PARAMETERS},
        "properties": data["properties"],
        "dois": data["dois"],
        "scope": data["scope"],
        "state": data["state"],
        "message": data["message"],
        "started_at": data["started_at"],
        "finished_at": data["finished_at"],
        "traced": data["traced"],
        "prompt_versions_json": json.dumps(data["prompt_versions"]),
        "prompt_numbers_json": json.dumps(data["prompt_numbers"]),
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
            "settings",
            "chunk_version",
            *RECORDED_PARAMETERS,
            "properties",
            "dois",
            "scope",
            "state",
            "message",
            "started_at",
            "finished_at",
            "traced",
        )
    }
    data["settings"] = data["settings"] or ""  # runs stored before Phase 3
    data["keyword_search"] = bool(node.get("keyword_search"))  # older runs had none
    data["properties"] = list(data["properties"] or [])
    data["dois"] = list(data["dois"] or [])
    data["prompt_versions"] = json.loads(node.get("prompt_versions_json") or "{}")
    data["prompt_numbers"] = json.loads(node.get("prompt_numbers_json") or "{}")
    data["outcomes"] = json.loads(node.get("outcomes_json") or "[]")
    return AnalysisRun.model_validate(data)


# A run links to the Prompt Set Version each Property used; a version that is not stored (a
# Prompt Set from elsewhere) gets no link, rather than an empty version node.
_SAVE_RUN = """
MERGE (r:AnalysisRun {id: $node.id})
SET r += $node
WITH r
UNWIND $used AS used
MATCH (v:PromptSetVersion {property: used.property, number: used.number})
MERGE (r)-[:USED_PROMPT {property: used.property}]->(v)
"""


def _used_prompts(run: AnalysisRun) -> list[dict[str, Any]]:
    return [
        {"property": prop.value, "number": number} for prop, number in run.prompt_numbers.items()
    ]


class Neo4jAnalysisStore(Neo4jStore):
    def save_run(self, run: AnalysisRun) -> None:
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    _SAVE_RUN, node=run_to_node(run), used=_used_prompts(run)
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
        def write(tx: Any) -> None:
            lock_document(tx, finding.doi)
            tx.run(
                """
                MERGE (d:Document {doi: $doi})
                ON CREATE SET d.file_name = $file_name,
                              d.source_type = 'pdf',
                              d.updated_at = datetime()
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

        with self._session() as session:
            session.execute_write(write)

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

    def finding_refs(
        self, dois: Collection[str], method: AnalysisMethod, rendition: Rendition
    ) -> list[FindingRef]:
        with self._session() as session:
            return session.execute_read(
                lambda tx: [
                    FindingRef(
                        key=record["key"],
                        doi=record["doi"],
                        property=Property(record["property"]),
                        text_hash=record["text_hash"],
                        run_ids=frozenset(record["run_ids"]),
                    )
                    for record in tx.run(
                        """
                        MATCH (d:Document)-[:HAS_FINDING]->(f:PropertyFinding)
                        WHERE d.doi IN $dois AND f.method = $method AND f.rendition = $rendition
                        OPTIONAL MATCH (r:AnalysisRun)-[:INCLUDES]->(f)
                        RETURN f.key AS key, f.doi AS doi, f.property AS property,
                               f.text_hash AS text_hash, collect(r.id) AS run_ids
                        """,
                        dois=list(dois),
                        method=method.value,
                        rendition=rendition.value,
                    )
                ]
            )

    def used_seeds(self) -> set[int]:
        with self._session() as session:
            return session.execute_read(
                lambda tx: {
                    record["seed"]
                    for record in tx.run(
                        """
                        MATCH (r:AnalysisRun) WHERE r.seed IS NOT NULL RETURN r.seed AS seed
                        UNION
                        MATCH (f:PropertyFinding) WHERE f.seed IS NOT NULL RETURN f.seed AS seed
                        """
                    )
                }
            )

    def delete_run(self, run_id: str) -> int:
        """As AnalysisStore.delete_run, and also drops the Documents the removed Findings leave
        with no relationship at all (no Chunks, no Indexing outcome, no other Findings)."""
        with self._session() as session:
            return session.execute_write(lambda tx: _delete_run(tx, run_id))


def _delete_run(tx, run_id: str) -> int:
    record = tx.run(
        """
        MATCH (r:AnalysisRun {id: $id})-[:INCLUDES]->(f:PropertyFinding)
        WHERE NOT EXISTS { MATCH (other:AnalysisRun)-[:INCLUDES]->(f) WHERE other.id <> $id }
        OPTIONAL MATCH (d:Document)-[:HAS_FINDING]->(f)
        RETURN collect(DISTINCT f.key) AS keys, collect(DISTINCT d.doi) AS dois
        """,
        id=run_id,
    ).single()
    keys, dois = record["keys"], record["dois"]
    tx.run("MATCH (r:AnalysisRun {id: $id}) DETACH DELETE r", id=run_id).consume()
    tx.run("MATCH (f:PropertyFinding) WHERE f.key IN $keys DETACH DELETE f", keys=keys).consume()
    tx.run("MATCH (d:Document) WHERE d.doi IN $dois AND NOT (d)--() DELETE d", dois=dois).consume()
    return len(keys)


def pdf_file_name(doi: str) -> str:
    """Fallback PDF name for a DOI (first '/' -> '_'); the real name keeps the DOI's case."""
    return doi.replace("/", "_", 1) + ".pdf"
