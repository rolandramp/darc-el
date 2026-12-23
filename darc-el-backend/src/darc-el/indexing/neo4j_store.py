"""Neo4j storage of Rendition Chunks: (:Document {doi})-[:HAS_CHUNK]->(:DocumentChunk {rendition, chunk_set, page}),
and of the last Indexing outcome per Rendition and Chunk set:
(:Document)-[:HAS_INDEX]->(:RenditionIndex {rendition, chunk_set}). `chunk_set` is the set's id."""

from __future__ import annotations

import json
from typing import Literal

from corpus import SourceText
from infra.neo4j import Neo4jConnection
from vocabulary import Rendition

from .store import IndexRecord, RenditionChunk, RetrievedChunk
from .versions import ChunkSet


class Neo4jChunkStore:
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
            self.connection.ensure_schema(session)
            self._schema_ready = True
        return session

    def count(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> int:
        with self._session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (:Document {doi: $doi})-[:HAS_CHUNK]->
                          (c:DocumentChunk {rendition: $rendition, chunk_set: $chunk_set})
                    WHERE c.embedding IS NOT NULL
                    RETURN count(c) AS n
                    """,
                    doi=doi,
                    rendition=rendition.value,
                    chunk_set=chunk_set.id,
                ).single()
            )
        return int(record["n"]) if record else 0

    def replace(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        chunks: list[RenditionChunk],
        source_text: SourceText,
    ) -> None:
        dimensions = {len(c.embedding) for c in chunks if c.embedding is not None}
        if len(dimensions) > 1:
            raise ValueError(f"Chunks carry embeddings of mixed sizes: {sorted(dimensions)}")
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MERGE (d:Document {doi: $doi})
                    ON CREATE SET d.file_name = $file_name,
                                  d.source_type = 'pdf',
                                  d.updated_at = datetime()
                    MERGE (d)-[:HAS_INDEX]->
                          (i:RenditionIndex {rendition: $rendition, chunk_set: $chunk_set})
                    SET i.text_hash = $text_hash, i.figure_values = $figure_values
                    WITH d
                    OPTIONAL MATCH (d)-[:HAS_CHUNK]->
                          (old:DocumentChunk {rendition: $rendition, chunk_set: $chunk_set})
                    DETACH DELETE old
                    WITH DISTINCT d
                    UNWIND $chunks AS chunk
                      CREATE (c:DocumentChunk)
                      SET c.index = chunk.index,
                          c.page = chunk.page,
                          c.text = chunk.text,
                          c.embedding = chunk.embedding,
                          c.rendition = $rendition,
                          c.chunk_set = $chunk_set
                      CREATE (d)-[:HAS_CHUNK]->(c)
                    """,
                    doi=doi,
                    file_name=file_name,
                    rendition=rendition.value,
                    chunk_set=chunk_set.id,
                    text_hash=source_text.text_hash,
                    figure_values=source_text.figure_values,
                    chunks=[
                        {"index": c.index, "page": c.page, "text": c.text, "embedding": c.embedding}
                        for c in chunks
                    ],
                ).consume()
            )

    def source_text(self, doi: str, rendition: Rendition, chunk_set: ChunkSet) -> SourceText:
        with self._session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (:Document {doi: $doi})-[:HAS_INDEX]->
                          (i:RenditionIndex {rendition: $rendition, chunk_set: $chunk_set})
                    RETURN i.text_hash AS text_hash, i.figure_values AS figure_values
                    """,
                    doi=doi,
                    rendition=rendition.value,
                    chunk_set=chunk_set.id,
                ).single()
            )
        if record is None:
            return SourceText()
        return SourceText(
            text_hash=record["text_hash"], figure_values=bool(record["figure_values"])
        )

    def search(
        self,
        doi: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        vector: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        # A paper has tens of chunks per Rendition and set: exact scoring is cheap and,
        # unlike a vector index, needs no filtering after the fact.
        with self._session() as session:
            rows = session.execute_read(
                lambda tx: [
                    dict(record)
                    for record in tx.run(
                        """
                        MATCH (:Document {doi: $doi})-[:HAS_CHUNK]->
                              (c:DocumentChunk {rendition: $rendition, chunk_set: $chunk_set})
                        WHERE c.embedding IS NOT NULL
                        WITH c, vector.similarity.cosine(c.embedding, $vector) AS score
                        RETURN c.index AS index, c.page AS page, c.text AS text, score
                        ORDER BY score DESC
                        LIMIT $top_k
                        """,
                        doi=doi,
                        rendition=rendition.value,
                        chunk_set=chunk_set.id,
                        vector=vector,
                        top_k=top_k,
                    )
                ]
            )
        return [RetrievedChunk.model_validate(row) for row in rows]

    def record_index(
        self,
        doi: str,
        file_name: str,
        rendition: Rendition,
        chunk_set: ChunkSet,
        status: Literal["indexed", "failed"],
        chunk_count: int = 0,
        source_hash: str | None = None,
        error: str | None = None,
    ) -> None:
        # A failure keeps indexed_at and source_hash: they describe the Chunks that survive it.
        # `replace` writes text_hash and figure_values, together with the Chunks.
        updates = (
            "SET i.chunk_version = $chunk_version, i.chunk_values_json = $chunk_values_json, "
            "i.embedding_model = $embedding_model "
        ) + (
            "SET i.status = 'indexed', i.chunk_count = $chunk_count, i.source_hash = $source_hash, "
            "i.indexed_at = datetime(), i.error = null"
            if status == "indexed"
            else "SET i.status = 'failed', i.error = $error, i.failed_at = datetime()"
        )
        with self._session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MERGE (d:Document {doi: $doi})
                    ON CREATE SET d.file_name = $file_name, d.updated_at = datetime()
                    MERGE (d)-[:HAS_INDEX]->
                          (i:RenditionIndex {rendition: $rendition, chunk_set: $chunk_set})
                    """
                    + updates,
                    doi=doi,
                    file_name=file_name,
                    rendition=rendition.value,
                    chunk_set=chunk_set.id,
                    chunk_version=chunk_set.version.name,
                    chunk_values_json=json.dumps(chunk_set.version.effective_values()),
                    embedding_model=chunk_set.embedding_model,
                    chunk_count=chunk_count,
                    source_hash=source_hash,
                    error=error,
                ).consume()
            )

    def index_states(self) -> dict[tuple[str, Rendition, str], IndexRecord]:
        with self._session() as session:
            counts = session.execute_read(
                lambda tx: [
                    dict(record)
                    for record in tx.run(
                        """
                        MATCH (d:Document)-[:HAS_CHUNK]->(c:DocumentChunk)
                        WHERE d.doi IS NOT NULL AND c.embedding IS NOT NULL AND c.chunk_set IS NOT NULL
                        RETURN d.doi AS doi, c.rendition AS rendition, c.chunk_set AS chunk_set,
                               count(c) AS n
                        """
                    )
                ]
            )
            records = session.execute_read(
                lambda tx: [
                    dict(record)
                    for record in tx.run(
                        """
                        MATCH (d:Document)-[:HAS_INDEX]->(i:RenditionIndex)
                        WHERE d.doi IS NOT NULL AND i.chunk_set IS NOT NULL
                        RETURN d.doi AS doi, i.rendition AS rendition, i.chunk_set AS chunk_set,
                               i.chunk_version AS chunk_version,
                               i.chunk_values_json AS chunk_values_json,
                               i.embedding_model AS embedding_model, i.status AS status,
                               toString(i.indexed_at) AS indexed_at, i.source_hash AS source_hash,
                               i.error AS error
                        """
                    )
                ]
            )
        chunk_counts = {
            (row["doi"], Rendition(row["rendition"]), row["chunk_set"]): int(row["n"])
            for row in counts
            if row["rendition"] in Rendition._value2member_map_
        }
        states: dict[tuple[str, Rendition, str], IndexRecord] = {}
        for row in records:
            if row["rendition"] not in Rendition._value2member_map_:
                continue
            key = (row["doi"], Rendition(row["rendition"]), row["chunk_set"])
            states[key] = IndexRecord(
                status=row["status"] or "indexed",
                chunk_count=chunk_counts.get(key, 0),
                indexed_at=row["indexed_at"],
                source_hash=row["source_hash"],
                error=row["error"],
                chunk_version=row["chunk_version"],
                chunk_values=json.loads(row["chunk_values_json"] or "null"),
                embedding_model=row["embedding_model"],
            )
        for key, count in chunk_counts.items():
            states.setdefault(key, IndexRecord(status="indexed", chunk_count=count))
        return states

    def delete_document(self, doi: str) -> int:
        with self._session() as session:
            record = session.execute_write(
                lambda tx: tx.run(
                    """
                    MATCH (d:Document {doi: $doi})
                    OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:DocumentChunk)
                    OPTIONAL MATCH (d)-[:HAS_INDEX]->(i:RenditionIndex)
                    WITH d, collect(DISTINCT c) AS chunks, collect(DISTINCT i) AS indexes
                    FOREACH (node IN chunks | DETACH DELETE node)
                    FOREACH (node IN indexes | DETACH DELETE node)
                    WITH d, size(chunks) AS n
                    // Keep the Document while Findings still point to it.
                    FOREACH (_ IN CASE WHEN EXISTS { (d)--() } THEN [] ELSE [1] END | DELETE d)
                    RETURN n
                    """,
                    doi=doi,
                ).single()
            )
        return int(record["n"]) if record else 0
