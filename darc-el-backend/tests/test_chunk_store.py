"""The ChunkStore contract, run against the in-memory store and, when NEO4J_TEST_URI names a
throwaway database (it is wiped), against Neo4j; and the migration of Chunks stored before there
were Chunk sets."""

import json
import os
import unittest

from corpus import SourceText
from indexing import ChunkSet, InMemoryChunkStore, Neo4jChunkStore, RenditionChunk
from infra.neo4j import LEGACY_CHUNK_SET, Neo4jConnection, reset_applied
from vocabulary import Rendition

from tests.fakes import WINDOW

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")
DOI = "10.1000/a"
OTHER_DOI = "10.1000/b"
NOMIC = "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0"
OCR = Rendition.OCR

STRUCTURE = WINDOW.model_copy(update={"name": "structure-1200", "cutter": "structure"})
FIRST = ChunkSet(version=WINDOW, embedding_model=NOMIC)
SECOND = ChunkSet(version=STRUCTURE, embedding_model=NOMIC)
OTHER_MODEL = ChunkSet(version=WINDOW, embedding_model="other-embed")


class ChunkSetTest(unittest.TestCase):
    def test_renaming_a_version_keeps_its_set(self):
        renamed = WINDOW.model_copy(update={"name": "windows"})
        self.assertEqual(ChunkSet(version=renamed, embedding_model=NOMIC).id, FIRST.id)

    def test_other_values_or_another_embedding_model_make_another_set(self):
        larger = WINDOW.model_copy(update={"size": 1300})
        sets = [FIRST, SECOND, OTHER_MODEL, ChunkSet(version=larger, embedding_model=NOMIC)]
        self.assertEqual(len({chunk_set.id for chunk_set in sets}), 4)

    def test_the_migration_gives_existing_chunks_the_set_of_the_first_version(self):
        self.assertEqual(LEGACY_CHUNK_SET["chunk_set"], FIRST.id)
        self.assertEqual(LEGACY_CHUNK_SET["chunk_version"], WINDOW.name)
        self.assertEqual(
            json.loads(LEGACY_CHUNK_SET["chunk_values_json"]), WINDOW.effective_values()
        )
        self.assertEqual(LEGACY_CHUNK_SET["embedding_model"], NOMIC)


class ChunkStoreContract:
    def index(self, chunk_set, vectors, doi=DOI, source_hash="h", rendition=OCR):
        chunks = [
            RenditionChunk(
                doi=doi,
                rendition=rendition,
                index=i,
                page=i + 1,
                text=f"{chunk_set.version.name} {i}",
                embedding=vector,
            )
            for i, vector in enumerate(vectors)
        ]
        self.store.replace(doi, "a.pdf", rendition, chunk_set, chunks, SourceText())
        self.store.record_index(
            doi, "a.pdf", rendition, chunk_set, "indexed", len(chunks), source_hash
        )

    def texts(self, chunk_set, vector):
        return [c.text for c in self.store.search(DOI, OCR, chunk_set, vector, top_k=9)]

    def test_indexing_a_second_version_leaves_the_first_ones_chunks_unchanged(self):
        self.index(FIRST, [[1.0, 0.0], [0.0, 1.0]])
        chunks = self.store.search(DOI, OCR, FIRST, [0.1, 1.0], top_k=9)
        record = self.store.index_states()[(DOI, OCR, FIRST.id)]

        self.index(SECOND, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], source_hash="newer")
        self.index(SECOND, [[1.0, 0.0]], source_hash="newer")

        self.assertEqual(self.store.search(DOI, OCR, FIRST, [0.1, 1.0], top_k=9), chunks)
        self.assertEqual(self.store.count(DOI, OCR, FIRST), 2)
        self.assertEqual(self.store.count(DOI, OCR, SECOND), 1)
        states = self.store.index_states()
        self.assertEqual(set(states), {(DOI, OCR, FIRST.id), (DOI, OCR, SECOND.id)})
        self.assertEqual(states[(DOI, OCR, FIRST.id)], record)
        self.assertEqual(states[(DOI, OCR, SECOND.id)].source_hash, "newer")

    def test_search_ranks_one_documents_chunks_by_cosine(self):
        self.index(FIRST, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.index(FIRST, [[0.0, 1.0]], doi=OTHER_DOI)
        found = self.store.search(DOI, OCR, FIRST, [0.1, 1.0], top_k=2)
        self.assertEqual([c.index for c in found], [1, 2])
        self.assertEqual([c.page for c in found], [2, 3])

    def test_a_search_never_sees_chunks_of_another_embedding_model(self):
        self.index(FIRST, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(self.texts(OTHER_MODEL, [1.0, 0.0, 0.0]), [])
        self.assertEqual(self.store.count(DOI, OCR, OTHER_MODEL), 0)

        self.index(OTHER_MODEL, [[1.0, 0.0, 0.0]])
        self.assertEqual(len(self.texts(OTHER_MODEL, [1.0, 0.0, 0.0])), 1)
        self.assertEqual(len(self.texts(FIRST, [1.0, 0.0])), 2)

    def test_a_record_says_which_version_and_embedding_model_the_set_has(self):
        self.index(SECOND, [[1.0]])
        record = self.store.index_states()[(DOI, OCR, SECOND.id)]
        self.assertEqual(record.chunk_version, "structure-1200")
        self.assertEqual(
            record.chunk_values,
            {
                "cutter": "structure",
                "revision": 1,
                "size": 1200,
                "overlap": 150,
                "cleanup": False,
                "context": False,
            },
        )
        self.assertEqual(record.embedding_model, NOMIC)
        self.assertEqual((record.status, record.chunk_count), ("indexed", 1))

    def test_a_failure_is_recorded_for_its_set_only_and_keeps_what_was_indexed(self):
        self.index(FIRST, [[1.0]])
        self.index(SECOND, [[1.0]])
        self.store.record_index(DOI, "a.pdf", OCR, SECOND, "failed", error="embed down")
        states = self.store.index_states()
        self.assertEqual(states[(DOI, OCR, FIRST.id)].status, "indexed")
        failed = states[(DOI, OCR, SECOND.id)]
        self.assertEqual((failed.status, failed.error), ("failed", "embed down"))
        self.assertEqual((failed.source_hash, failed.chunk_count), ("h", 1))

    def test_a_set_knows_the_text_its_chunks_were_cut_from(self):
        self.assertEqual(self.store.source_text(DOI, OCR, FIRST), SourceText())
        self.index(FIRST, [[1.0]])  # a text without a hash
        self.assertEqual(self.store.source_text(DOI, OCR, FIRST), SourceText())
        text = SourceText(text_hash="t", figure_values=True)
        chunk = RenditionChunk(
            doi=DOI, rendition=OCR, index=0, page=1, text="cut from t", embedding=[1.0]
        )
        # Known as soon as the Chunks are: before, or without, their Indexing outcome.
        self.store.replace(DOI, "a.pdf", OCR, SECOND, [chunk], text)
        self.assertEqual(self.store.source_text(DOI, OCR, SECOND), text)
        self.assertEqual(self.store.source_text(DOI, OCR, FIRST), SourceText())
        self.assertEqual(self.store.index_states()[(DOI, OCR, SECOND.id)].chunk_count, 1)
        # Both outcomes leave it alone, as the Chunks are still the same.
        self.store.record_index(DOI, "a.pdf", OCR, SECOND, "indexed", 1, "h")
        self.store.record_index(DOI, "a.pdf", OCR, SECOND, "failed", error="embed down")
        self.assertEqual(self.store.source_text(DOI, OCR, SECOND), text)
        # Chunks of a text without a hash forget the earlier one.
        self.index(SECOND, [[1.0]])
        self.assertEqual(self.store.source_text(DOI, OCR, SECOND), SourceText())
        self.store.replace(DOI, "a.pdf", OCR, SECOND, [chunk], text)
        self.store.delete_document(DOI)
        self.assertEqual(self.store.source_text(DOI, OCR, SECOND), SourceText())

    def test_a_first_failure_names_its_version_too(self):
        self.store.record_index(DOI, "a.pdf", OCR, SECOND, "failed", error="embed down")
        record = self.store.index_states()[(DOI, OCR, SECOND.id)]
        self.assertEqual((record.chunk_version, record.chunk_count), ("structure-1200", 0))

    def test_deleting_a_document_removes_every_set(self):
        self.index(FIRST, [[1.0], [1.0]])
        self.index(SECOND, [[1.0]])
        self.index(OTHER_MODEL, [[1.0]], rendition=Rendition.PYPDF)
        self.index(FIRST, [[1.0]], doi=OTHER_DOI)
        self.assertEqual(self.store.delete_document(DOI), 4)
        self.assertEqual(set(self.store.index_states()), {(OTHER_DOI, OCR, FIRST.id)})


class InMemoryChunkStoreTest(ChunkStoreContract, unittest.TestCase):
    def setUp(self):
        self.store = InMemoryChunkStore()


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI names no throwaway Neo4j")
class Neo4jFixture(unittest.TestCase):
    def setUp(self):
        self.connection = Neo4jConnection(
            uri=NEO4J_TEST_URI,
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=os.getenv("NEO4J_TEST_PASS", ""),
        )
        self.driver = self.connection.create_driver()
        self.addCleanup(self.driver.close)
        self.cypher("MATCH (n) DETACH DELETE n")
        self.store = self.new_store()

    def new_store(self):
        store = Neo4jChunkStore(self.connection)
        self.addCleanup(store.close)
        return store

    def cypher(self, query, **params):
        with self.driver.session() as session:
            return session.run(query, **params).data()


class Neo4jChunkStoreTest(ChunkStoreContract, Neo4jFixture):
    pass


class MigrationTest(Neo4jFixture):
    """A database as the version before Chunk sets left it."""

    def setUp(self):
        super().setUp()
        self.addCleanup(self.cypher, "DROP INDEX document_chunk_embedding IF EXISTS")
        self.cypher(
            "CREATE VECTOR INDEX document_chunk_embedding IF NOT EXISTS "
            "FOR (c:DocumentChunk) ON c.embedding OPTIONS {indexConfig: "
            "{`vector.dimensions`: 2, `vector.similarity_function`: 'cosine'}}"
        )
        self.cypher(
            """
            CREATE (d:Document {doi: $doi, file_name: 'a.pdf'})
            CREATE (d)-[:HAS_INDEX]->(:RenditionIndex {rendition: 'ocr', status: 'indexed',
                    chunk_count: 2, source_hash: 'h', indexed_at: datetime()})
            CREATE (d)-[:HAS_INDEX]->(:RenditionIndex {rendition: 'pypdf', status: 'failed',
                    error: 'embed down'})
            FOREACH (i IN [0, 1] | CREATE (d)-[:HAS_CHUNK]->(:DocumentChunk
                {rendition: 'ocr', index: i, page: 1, text: 't' + i, embedding: [1.0, toFloat(i)]}))
            // Indexed before outcomes were kept: Chunks without a record.
            CREATE (e:Document {doi: $other, file_name: 'b.pdf'})
            CREATE (e)-[:HAS_CHUNK]->(:DocumentChunk
                {rendition: 'ocr', index: 0, page: 1, text: 't', embedding: [1.0, 0.0]})
            """,
            doi=DOI,
            other=OTHER_DOI,
        )
        self.start()

    def start(self):
        """What a new backend process does on its first use of the database."""
        reset_applied()
        self.store = self.new_store()
        return self.store.index_states()

    def database(self):
        nodes = self.cypher(
            "MATCH (n) RETURN labels(n) AS labels, properties(n) AS properties, elementId(n) AS id "
            "ORDER BY id"
        )
        return nodes, self.cypher("SHOW INDEXES YIELD name RETURN name ORDER BY name")

    def test_existing_chunks_become_the_window_version_with_nomic(self):
        states = self.store.index_states()
        self.assertEqual(
            set(states),
            {
                (DOI, OCR, FIRST.id),
                (DOI, Rendition.PYPDF, FIRST.id),
                (OTHER_DOI, OCR, FIRST.id),
            },
        )
        record = states[(DOI, OCR, FIRST.id)]
        self.assertEqual((record.status, record.chunk_count), ("indexed", 2))
        self.assertEqual(record.source_hash, "h")
        self.assertEqual(record.chunk_version, "window-1200-150")
        self.assertEqual(record.chunk_values, WINDOW.effective_values())
        self.assertEqual(record.embedding_model, NOMIC)
        self.assertEqual(states[(DOI, Rendition.PYPDF, FIRST.id)].status, "failed")
        self.assertEqual(states[(OTHER_DOI, OCR, FIRST.id)].chunk_count, 1)
        self.assertEqual(
            [c.text for c in self.store.search(DOI, OCR, FIRST, [0.0, 1.0], top_k=2)], ["t1", "t0"]
        )

    def test_a_second_start_changes_nothing(self):
        before = self.database()
        self.start()
        self.assertEqual(self.database(), before)

    def test_the_vector_index_is_gone_and_stays_gone(self):
        self.store.replace(
            DOI,
            "a.pdf",
            OCR,
            SECOND,
            [RenditionChunk(doi=DOI, rendition=OCR, index=0, page=1, text="t", embedding=[1.0])],
            SourceText(),
        )
        names = [row["name"] for row in self.cypher("SHOW INDEXES YIELD name RETURN name")]
        self.assertNotIn("document_chunk_embedding", names)


if __name__ == "__main__":
    unittest.main()
