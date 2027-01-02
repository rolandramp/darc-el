"""The AnalysisStore contract, run against the in-memory store and, when NEO4J_TEST_URI names a
throwaway database (it is wiped), against Neo4j."""

import os
import unittest
from typing import TYPE_CHECKING, Any

from analysis import (
    AnalysisRunRequest,
    FindingRef,
    InMemoryAnalysisStore,
    Neo4jAnalysisStore,
    Neo4jPromptSetRepository,
)
from analysis.prompt_store import reset_seeded
from corpus import SourceText
from indexing import Neo4jChunkStore, RenditionChunk
from infra.neo4j import Neo4jConnection
from vocabulary import AnalysisMethod, Property, Rendition

from tests.fakes import WINDOW_SET
from tests.paths import SEED_ZIP
from tests.test_analysis_run_service import A, B, RunFixture, save_stricter
from tests.typed import present

NEO4J_TEST_URI = os.getenv("NEO4J_TEST_URI")


# As tests.typed.ContractCase, with the RunFixture that both stores' tests are built on.
if TYPE_CHECKING:
    RunFixtureMixin = RunFixture
else:
    RunFixtureMixin = object


class StoreContract(RunFixtureMixin):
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

    def test_a_run_and_its_findings_keep_their_model_parameters(self):
        sent: dict[str, Any] = {"seed": 0, "presence_penalty": -0.5, "top_k": 20}
        not_sent: dict[str, Any] = dict.fromkeys(sent)
        for parameters in (sent, not_sent):
            with self.subTest(parameters):
                run = self.service().run(
                    AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], **parameters)
                )
                for record in (
                    present(self.store.get_run(run.id)),
                    *self.store.run_findings(run.id),
                ):
                    self.assertEqual({name: getattr(record, name) for name in sent}, parameters)
                    self.assertIs(record.use_json_schema, True)

    def test_a_run_keeps_the_chunk_version_it_searched(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        self.assertIsNone(present(self.store.get_run(run.id)).chunk_version)
        self.store.save_run(run.model_copy(update={"chunk_version": "small"}))
        self.assertEqual(present(self.store.get_run(run.id)).chunk_version, "small")
        self.assertEqual([r.chunk_version for r in self.store.list_runs()], ["small"])

    def test_a_run_keeps_whether_it_searched_by_keyword(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        self.assertIs(present(self.store.get_run(run.id)).keyword_search, False)
        self.store.save_run(run.model_copy(update={"keyword_search": True}))
        self.assertIs(present(self.store.get_run(run.id)).keyword_search, True)

    def test_a_finding_keeps_the_text_the_model_was_shown(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        finding = self.store.run_findings(run.id)[0]
        shown = "[page 2]\nη = 310 mV"
        self.store.save_finding(run.id, finding.model_copy(update={"shown_text": shown}))
        self.assertEqual(present(self.store.get_finding(finding.key)).shown_text, shown)
        self.assertIn(shown, [f.shown_text for f in self.store.run_findings(run.id)])

    def test_used_seeds_are_those_of_runs_and_findings(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A])
        self.service().run(request)
        self.assertEqual(self.store.used_seeds(), set())
        run = self.service().run(request.model_copy(update={"seed": 7}))
        self.assertEqual(self.store.used_seeds(), {7})
        # A run without Findings, and Findings of a run that now says another seed.
        self.store.save_run(run.model_copy(update={"id": "empty", "seed": 8}))
        self.store.save_run(run.model_copy(update={"seed": 9}))
        self.assertEqual(self.store.used_seeds(), {7, 8, 9})

    def test_finding_refs_name_every_run_that_includes_the_finding(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first, second = self.service().run(request), self.service().run(request)
        prompted, ocr = AnalysisMethod.PROMPTED, Rendition.OCR

        [ref] = self.store.finding_refs([A], prompted, ocr)

        finding = next(f for f in self.store.run_findings(first.id) if f.doi == A)
        self.assertEqual(
            ref,
            FindingRef(
                finding.key, A, Property.OVERPOTENTIAL, None, frozenset({first.id, second.id})
            ),
        )
        self.assertEqual(self.store.finding_refs([A], prompted, Rendition.PYPDF), [])
        self.assertEqual(self.store.finding_refs([A], AnalysisMethod.RETRIEVAL, ocr), [])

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
            uri=present(NEO4J_TEST_URI),
            user=os.getenv("NEO4J_TEST_USER", "neo4j"),
            password=os.getenv("NEO4J_TEST_PASS", ""),
        )
        self.store = self.neo4j = Neo4jAnalysisStore(connection)
        self.addCleanup(self.neo4j.close)
        self.cypher("MATCH (n) DETACH DELETE n")
        reset_seeded()  # the database was wiped
        self.prompt_sets = Neo4jPromptSetRepository(connection, seed_zip=SEED_ZIP)
        self.addCleanup(self.prompt_sets.close)

    def used_prompts(self, run_id):
        return self.cypher(
            """
            MATCH (:AnalysisRun {id: $id})-[u:USED_PROMPT]->(v:PromptSetVersion)
            RETURN u.property AS property, v.property AS version_of, v.number AS number
            ORDER BY property
            """,
            id=run_id,
        )

    def test_a_run_links_to_the_prompt_set_version_each_property_used(self):
        stricter = save_stricter(self.prompt_sets, Property.STABILITY)
        overpotential = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        )
        save_stricter(self.prompt_sets, Property.STABILITY)  # after the run: not linked

        self.assertEqual(
            self.used_prompts(run.id),
            [
                {
                    "property": "overpotential",
                    "version_of": "overpotential",
                    "number": overpotential.number,
                },
                {"property": "stability", "version_of": "stability", "number": stricter.number},
            ],
        )
        self.assertEqual(present(self.store.get_run(run.id)).prompt_numbers, run.prompt_numbers)

    def test_a_run_stored_before_versions_has_no_links_and_still_lists_and_loads(self):
        self.cypher(
            """
            CREATE (:AnalysisRun {id: 'old', method: 'prompted', rendition: 'ocr', model: 'm',
                    properties: ['overpotential'], dois: [], state: 'completed', message: '',
                    started_at: '2026-01-01T00:00:00+00:00',
                    prompt_versions_json: '{"overpotential": "v3+0123456789ab"}'})
            """
        )
        self.assertEqual([run.id for run in self.store.list_runs()], ["old"])
        old = present(self.store.get_run("old"))
        self.assertEqual(old.prompt_versions, {Property.OVERPOTENTIAL: "v3+0123456789ab"})
        self.assertEqual(old.prompt_numbers, {})
        self.assertIs(old.keyword_search, False)
        self.assertEqual(self.used_prompts("old"), [])

    def cypher(self, query, **params):
        with self.neo4j._session() as session:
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
        store = Neo4jChunkStore(self.neo4j.connection)
        self.addCleanup(store.close)
        return store

    def index(self, chunks, doi):
        chunk = RenditionChunk(doi=doi, rendition=Rendition.OCR, index=0, page=1, text="x")
        chunks.replace(doi, "x.pdf", Rendition.OCR, WINDOW_SET, [chunk], SourceText())
        chunks.record_index(doi, "x.pdf", Rendition.OCR, WINDOW_SET, "indexed", chunk_count=1)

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
