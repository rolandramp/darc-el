"""The AnalysisStore contract, run against the in-memory store and, when NEO4J_TEST_URI names a
throwaway database (it is wiped), against Neo4j."""

import os
import unittest

from analysis import AnalysisRunRequest, InMemoryAnalysisStore, Neo4jAnalysisStore
from indexing import Neo4jChunkStore, RenditionChunk
from infra.neo4j import Neo4jConnection
from vocabulary import Property, Rendition

from tests.test_analysis_run_service import A, B, RunFixture

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")


class StoreContract:
    def test_deleting_a_run_removes_only_the_findings_no_other_run_includes(self):
        first = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        second = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        )
        self.assertEqual(second.summary()["reused"], 2)
        stability = [
            f.key for f in self.store.run_findings(second.id) if f.property == Property.STABILITY
        ]

        self.assertEqual(self.store.delete_run(second.id), 2)

        self.assertIsNone(self.store.get_run(second.id))
        self.assertEqual([run.id for run in self.store.list_runs()], [first.id])
        self.assertTrue(all(self.store.get_finding(key) is None for key in stability))
        kept = self.store.run_findings(first.id)
        self.assertEqual(len(kept), 2)
        self.assertTrue(all(self.store.get_finding(f.key) is not None for f in kept))

        self.assertEqual(self.store.delete_run(first.id), 2)
        self.assertEqual(self.store.list_runs(), [])
        self.assertTrue(all(self.store.get_finding(f.key) is None for f in kept))

    def test_deleting_an_unknown_run_removes_nothing(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        self.assertEqual(self.store.delete_run("nope"), 0)
        self.assertEqual(len(self.store.run_findings(run.id)), 2)


class InMemoryStoreTest(StoreContract, RunFixture):
    def setUp(self):
        super().setUp()
        self.store = InMemoryAnalysisStore()


@unittest.skipUnless(NEO4J_TEST_URI, "NEO4J_TEST_URI names no throwaway Neo4j")
class Neo4jStoreTest(StoreContract, RunFixture):
    def setUp(self):
        super().setUp()
        connection = Neo4jConnection(
            uri=NEO4J_TEST_URI,
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=os.getenv("NEO4J_TEST_PASS", ""),
        )
        self.store = Neo4jAnalysisStore(connection)
        self.addCleanup(self.store.close)
        self.cypher("MATCH (n) DETACH DELETE n")

    def cypher(self, query, **params):
        with self.store._session() as session:
            return session.run(query, **params).data()

    def documents(self):
        return {row["doi"] for row in self.cypher("MATCH (d:Document) RETURN d.doi AS doi")}

    def test_deleting_the_last_run_drops_documents_left_without_relationships(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        self.cypher(
            "MATCH (d:Document {doi: $doi}) CREATE (d)-[:HAS_CHUNK]->(:DocumentChunk)", doi=A
        )
        self.store.delete_run(run.id)
        self.assertEqual(self.documents(), {A})

    def chunk_store(self):
        store = Neo4jChunkStore(self.store.connection)
        self.addCleanup(store.close)
        return store

    def index(self, chunks, doi):
        chunk = RenditionChunk(doi=doi, rendition=Rendition.OCR, index=0, page=1, text="x")
        chunks.replace(doi, "x.pdf", Rendition.OCR, [chunk])
        chunks.record_index(doi, "x.pdf", Rendition.OCR, "indexed", chunk_count=1)

    def test_deleting_a_document_without_findings_drops_its_node(self):
        chunks = self.chunk_store()
        self.index(chunks, B)
        self.assertEqual(chunks.delete_document(B), 1)
        self.assertEqual(self.documents(), set())

    def test_deleting_a_document_keeps_its_node_and_findings(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        chunks = self.chunk_store()
        self.index(chunks, A)
        self.assertEqual(chunks.delete_document(A), 1)
        self.assertIn(A, self.documents())
        self.assertEqual(chunks.index_states(), {})
        self.assertEqual(len(self.store.run_findings(run.id)), 2)


if __name__ == "__main__":
    unittest.main()
