"""Neo4j storage of Rendition Chunks: (:Document {doi})-[:HAS_CHUNK]->(:DocumentChunk {rendition, page})."""

from __future__ import annotations

from core.property_analysis import Rendition
from service.chunk_store import RenditionChunk, RetrievedChunk
from service.neo4j_document_service import Neo4jDocumentService


class Neo4jChunkStore:
    def __init__(self, connection: Neo4jDocumentService | None = None) -> None:
        self.connection = connection or Neo4jDocumentService()
        self._driver = None
        self._schema_ready = False

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def _session(self):
        if self._driver is None:
            self._driver = self.connection._create_driver()
        session = self._driver.session()
        if not self._schema_ready:
            self.connection.ensure_schema(session)
            self._schema_ready = True
        return session

    def count(self, doi: str, rendition: Rendition) -> int:
        with self._session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (:Document {doi: $doi})-[:HAS_CHUNK]->(c:DocumentChunk {rendition: $rendition})
                    WHERE c.embedding IS NOT NULL
                    RETURN count(c) AS n
                    """,
                    doi=doi,
                    rendition=rendition.value,
                ).single()
            )
        return int(record["n"]) if record else 0

    def replace(
        self, doi: str, file_name: str, rendition: Rendition, chunks: list[RenditionChunk]
    ) -> None:
        dimensions = {len(c.embedding) for c in chunks if c.embedding is not None}
        if len(dimensions) > 1:
            raise ValueError(f"Chunks carry embeddings of mixed sizes: {sorted(dimensions)}")
        with self._session() as session:
            if dimensions:
                # The same index serves POST /search over every chunk.
                session.run(
                    Neo4jDocumentService._vector_index_statement(dimensions.pop())
                ).consume()
            session.execute_write(
                lambda tx: tx.run(
                    """
                    MERGE (d:Document {doi: $doi})
                    ON CREATE SET d.file_name = $file_name,
                                  d.source_type = 'pdf',
                                  d.updated_at = datetime()
                    WITH d
                    OPTIONAL MATCH (d)-[:HAS_CHUNK]->(old:DocumentChunk {rendition: $rendition})
                    DETACH DELETE old
                    WITH DISTINCT d
                    UNWIND $chunks AS chunk
                      CREATE (c:DocumentChunk)
                      SET c.index = chunk.index,
                          c.page = chunk.page,
                          c.text = chunk.text,
                          c.embedding = chunk.embedding,
                          c.rendition = $rendition
                      CREATE (d)-[:HAS_CHUNK]->(c)
                    """,
                    doi=doi,
                    file_name=file_name,
                    rendition=rendition.value,
                    chunks=[
                        {"index": c.index, "page": c.page, "text": c.text, "embedding": c.embedding}
                        for c in chunks
                    ],
                ).consume()
            )

    def search(
        self, doi: str, rendition: Rendition, vector: list[float], top_k: int
    ) -> list[RetrievedChunk]:
        # A paper has tens of chunks per Rendition: exact scoring is cheap and,
        # unlike the vector index, needs no filtering after the fact.
        with self._session() as session:
            rows = session.execute_read(
                lambda tx: [
                    dict(record)
                    for record in tx.run(
                        """
                        MATCH (:Document {doi: $doi})-[:HAS_CHUNK]->(c:DocumentChunk {rendition: $rendition})
                        WHERE c.embedding IS NOT NULL
                        WITH c, vector.similarity.cosine(c.embedding, $vector) AS score
                        RETURN c.index AS index, c.page AS page, c.text AS text, score
                        ORDER BY score DESC
                        LIMIT $top_k
                        """,
                        doi=doi,
                        rendition=rendition.value,
                        vector=vector,
                        top_k=top_k,
                    )
                ]
            )
        return [RetrievedChunk.model_validate(row) for row in rows]
