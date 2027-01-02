import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import (
    PROMPTED_SETTINGS,
    AnalysisRunRequest,
    AnalysisRunService,
    InMemoryAnalysisStore,
    MethodBuilder,
    PromptTrialRequest,
    PromptTrialService,
    PropertyAsker,
    RetrievalMethod,
    format_trial,
    passage,
)
from corpus import RenditionStore
from fastapi.testclient import TestClient
from indexing import (
    InMemoryChunkStore,
    RenditionIndexService,
    chunk_document,
)
from infra.neo4j import CONSTRAINTS, Neo4jConnection, ensure_schema, reset_applied
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import MemoryStorage, Workspace

import main
from tests.fakes import (
    CHAT_PARAMETERS,
    CHUNK_VERSIONS,
    TWO_CHUNK_VERSIONS,
    WINDOW,
    WINDOW_SET,
    FakeChatClient,
    FakeModels,
    answer_timeout,
    config_prompt_set_map,
    config_prompt_sets,
    last_passage,
    markdown,
)
from tests.paths import REPO_ROOT
from tests.typed import present

PROMPT_SETS = config_prompt_set_map()
DOI = "10.1039/d3mh02090h"
KEYWORDS = ("overpotential", "stability", "cost")


class FakeEmbedder:
    """Vectors count topic words, so similarity follows the topic of a text."""

    model_name = "fake-embed"

    def __init__(self, fail=False):
        self.fail = fail
        self.documents = 0

    def _vector(self, text):
        lowered = text.lower()
        return [float(lowered.count(word)) for word in KEYWORDS] + [0.1]

    def embed_documents(self, texts):
        if self.fail:
            raise ConnectionError("embed server down")
        self.documents += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


PAGES = {
    1: "Introduction about catalysts in general.",
    2: "The overpotential of S-FeCo is η = 310 mV at 10 mA cm-2.",
    3: "The stability test ran for 275 h without loss.",
    4: "References\n[1] someone",
}


def answer_from_passage(messages, _):
    text = last_passage(messages)
    if "η = 310 mV" in text and "overpotential_mV" in messages[0]["content"]:
        return {
            "reported": True,
            "values": [
                {
                    "evidence": "η = 310 mV",
                    "quantity": "overpotential_mV",
                    "value": 310,
                    "unit": "mV",
                    "material": "S-FeCo",
                    "conditions": "10 mA cm-2",
                }
            ],
        }
    return {"reported": False, "values": [], "statement": None, "statement_evidence": None}


class RetrievalFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "ocr" / "plain").mkdir(parents=True)
        (self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown(PAGES), encoding="utf-8"
        )
        self.renditions = RenditionStore(root=self.root)
        self.embedder = FakeEmbedder()
        self.chunks = InMemoryChunkStore()
        self.client = FakeChatClient(answer_from_passage)
        self.methods = MethodBuilder(
            self.renditions, embedder=self.embedder, chunks=self.chunks, versions=TWO_CHUNK_VERSIONS
        )

    def asker(self, model=None):
        return PropertyAsker(self.client, model or "m", **CHAT_PARAMETERS, retries=0)


class IndexingTest(RetrievalFixture):
    def test_chunks_are_page_bound_and_skip_back_matter(self):
        chunks, _ = chunk_document(self.renditions.read(DOI, Rendition.OCR), WINDOW)
        self.assertEqual([(c.index, c.page) for c in chunks], [(0, 1), (1, 2), (2, 3)])

    def test_long_page_gives_overlapping_chunks_on_that_page(self):
        (self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "x" * 3000, 2: "short"}), encoding="utf-8"
        )
        chunks, _ = chunk_document(self.renditions.read(DOI, Rendition.OCR), WINDOW)
        self.assertEqual([c.page for c in chunks], [1, 1, 1, 2])

    def test_index_skip_and_overwrite(self):
        indexer = RenditionIndexService(self.renditions, self.embedder, self.chunks, WINDOW)
        first = indexer.index(DOI, Rendition.OCR)
        self.assertEqual((first.status, first.chunk_count), ("indexed", 3))
        self.assertEqual(indexer.index(DOI, Rendition.OCR).status, "skipped")
        self.assertEqual(indexer.index(DOI, Rendition.OCR, overwrite=True).status, "indexed")
        self.assertEqual(self.embedder.documents, 6)

    def test_index_failures_are_outcomes(self):
        indexer = RenditionIndexService(
            self.renditions, FakeEmbedder(fail=True), self.chunks, WINDOW
        )
        outcomes = indexer.index_many(Rendition.OCR, [DOI, "10.1000/missing"])
        self.assertEqual([o.status for o in outcomes], ["failed", "failed"])
        self.assertIn("embed server down", present(outcomes[0].error))
        self.assertIn("no ocr Rendition", present(outcomes[1].error))

    def test_a_document_that_cannot_be_read_or_cut_does_not_stop_the_others(self):
        folder = self.root / "ocr" / "plain"
        (folder / "10.1000_bytes.md").write_bytes(b"## Page 1\n\n\xff")
        (folder / "10.1000_cut.md").write_text(markdown({1: "cut me"}), encoding="utf-8")

        def failing_cut(document, version):
            if document.doi == "10.1000/cut":
                raise ValueError("cannot be cut")
            return chunk_document(document, version)

        indexer = RenditionIndexService(self.renditions, self.embedder, self.chunks, WINDOW)
        with patch("indexing.indexer.chunk_document", failing_cut):
            outcomes = {o.doi: o for o in indexer.index_many(Rendition.OCR)}
        self.assertEqual(outcomes["10.1000/bytes"].status, "failed")
        self.assertIn("cannot be cut", present(outcomes["10.1000/cut"].error))
        self.assertEqual(outcomes[DOI].status, "indexed")

    def test_index_many_defaults_to_every_document(self):
        indexer = RenditionIndexService(self.renditions, self.embedder, self.chunks, WINDOW)
        self.assertEqual([o.doi for o in indexer.index_many(Rendition.OCR)], [DOI])


class RetrievalMethodTest(RetrievalFixture):
    def method(self, top_k=2):
        return RetrievalMethod(
            self.asker(),
            self.embedder,
            self.chunks,
            self.renditions,
            WINDOW,
            indexer=RenditionIndexService(self.renditions, self.embedder, self.chunks, WINDOW),
            top_k=top_k,
        )

    def test_indexes_on_demand_and_finds_with_page(self):
        result = self.method().find(DOI, Rendition.OCR, PROMPT_SETS[Property.OVERPOTENTIAL])
        self.assertEqual(self.chunks.count(DOI, Rendition.OCR, WINDOW_SET), 3)
        self.assertEqual(result.calls, 1)
        self.assertEqual(result.file_name, "10.1039_D3MH02090H.pdf")
        value = result.finding.values[0]
        self.assertTrue(value.evidence.verified)
        self.assertEqual(value.evidence.page, 2)
        self.assertIn(2, [c.page for c in result.retrieved])

    def test_keyword_search_ranks_every_chunk_of_a_set_it_has_just_created(self):
        method = self.methods.build(AnalysisMethod.RETRIEVAL, self.asker(), keyword_search=True)
        assert isinstance(method, RetrievalMethod)
        retrieved = method.retrieve(DOI, Rendition.OCR, PROMPT_SETS[Property.OVERPOTENTIAL])
        self.assertEqual([c.page for c in retrieved], [1, 2, 3])

    def test_a_missing_set_is_created_beside_the_others_and_an_existing_one_is_used_as_it_is(self):
        prompt_set = PROMPT_SETS[Property.OVERPOTENTIAL]
        self.method().retrieve(DOI, Rendition.OCR, prompt_set)
        self.assertEqual(self.embedder.documents, 3)
        (self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "Rewritten: overpotential 200 mV."}), encoding="utf-8"
        )

        # Another version cuts today's text; the Stale set of the first is still searched.
        other = self.methods.build(AnalysisMethod.RETRIEVAL, self.asker(), "small")
        assert isinstance(other, RetrievalMethod)
        texts = [c.text for c in other.retrieve(DOI, Rendition.OCR, prompt_set)]
        self.assertEqual(texts, ["Rewritten: overpotential 200 mV."])
        self.assertEqual(self.embedder.documents, 4)

        first = self.method(top_k=3).retrieve(DOI, Rendition.OCR, prompt_set)
        self.assertEqual([c.page for c in first], [1, 2, 3])
        self.assertEqual(self.embedder.documents, 4)

    def test_another_embedding_model_never_searches_the_first_ones_chunks(self):
        prompt_set = PROMPT_SETS[Property.OVERPOTENTIAL]
        self.method().retrieve(DOI, Rendition.OCR, prompt_set)

        class Wider(FakeEmbedder):
            model_name = "wider-embed"

            def _vector(self, text):
                return [*super()._vector(text), 0.2, 0.3]

        self.embedder = self.methods.embedder = Wider()
        retrieved = self.method(top_k=3).retrieve(DOI, Rendition.OCR, prompt_set)
        self.assertEqual((len(retrieved), self.embedder.documents), (3, 3))

    def test_retrieved_chunks_in_reading_order_with_page_labels(self):
        retrieved = self.method(top_k=3).retrieve(
            DOI, Rendition.OCR, PROMPT_SETS[Property.STABILITY]
        )
        self.assertEqual([c.index for c in retrieved], sorted(c.index for c in retrieved))
        self.assertIn("[page 3]", passage(retrieved))
        self.assertIn("[page 3]\nThe stability test", passage(retrieved))

    def test_model_sees_only_retrieved_chunks(self):
        self.method(top_k=1).find(DOI, Rendition.OCR, PROMPT_SETS[Property.STABILITY])
        shown = last_passage(self.client.calls[-1]["messages"])
        self.assertIn("stability test", shown)
        self.assertNotIn("Introduction", shown)

    def test_without_indexer_a_missing_index_is_an_error(self):
        method = RetrievalMethod(self.asker(), self.embedder, self.chunks, self.renditions, WINDOW)
        with self.assertRaises(FileNotFoundError):
            method.find(DOI, Rendition.OCR, PROMPT_SETS[Property.OVERPOTENTIAL])


class MethodBuilderTest(RetrievalFixture):
    def test_retrieval_needs_embedder_and_chunks(self):
        with self.assertRaises(ValueError):
            MethodBuilder(self.renditions).check(AnalysisMethod.RETRIEVAL)
        MethodBuilder(self.renditions).check(AnalysisMethod.PROMPTED)

    def test_settings(self):
        self.assertEqual(self.methods.settings(AnalysisMethod.PROMPTED), PROMPTED_SETTINGS)
        self.assertEqual(
            self.methods.settings(AnalysisMethod.RETRIEVAL),
            "top_k=8;chunks=1200/150;embedding=fake-embed",
        )


class RetrievalRunAndTrialTest(RetrievalFixture):
    def test_a_timeout_fails_that_finding_and_the_run_goes_on(self):
        self.client = FakeChatClient(
            lambda messages, n: answer_timeout() if n == 1 else answer_from_passage(messages, n)
        )
        run = AnalysisRunService(
            renditions=self.renditions,
            prompt_sets=config_prompt_sets(),
            asker_factory=self.asker,
            store=InMemoryAnalysisStore(),
            methods=self.methods,
        ).run(
            AnalysisRunRequest(
                method=AnalysisMethod.RETRIEVAL,
                properties=[Property.STABILITY, Property.OVERPOTENTIAL],
                dois=[DOI],
            )
        )
        self.assertEqual(run.state, "completed")
        self.assertEqual([o.status for o in run.outcomes], ["failed", "analysed"])
        self.assertIn("did not answer within 600 s", present(run.outcomes[0].error))
        self.assertEqual(len(self.client.calls), 2)

    def test_a_finding_keeps_the_text_the_model_was_shown_with_the_retrieval_method_only(self):
        store = InMemoryAnalysisStore()
        service = AnalysisRunService(
            self.renditions, config_prompt_sets(), self.asker, store, methods=self.methods
        )
        for method in AnalysisMethod:
            with self.subTest(method):
                run = service.run(
                    AnalysisRunRequest(
                        method=method, properties=[Property.OVERPOTENTIAL], dois=[DOI]
                    )
                )
                [finding] = store.run_findings(run.id)
                if method is AnalysisMethod.PROMPTED:
                    self.assertIsNone(finding.shown_text)
                    continue
                self.assertEqual(
                    finding.shown_text,
                    "[page 1]\nIntroduction about catalysts in general.\n\n"
                    "[page 2]\nThe overpotential of S-FeCo is η = 310 mV at 10 mA cm-2.\n\n"
                    "[page 3]\nThe stability test ran for 275 h without loss.",
                )
                sent = last_passage(self.client.calls[-1]["messages"])
                self.assertIn(present(finding.shown_text), sent)

    def test_a_run_on_stale_chunks_reuses_and_one_after_indexing_again_asks(self):
        def write(value, *frontmatter):
            pages = PAGES | {2: PAGES[2].replace("310", value)}
            head = "\n".join(["---", *frontmatter, "---", "", ""])
            path = self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md"
            path.write_text(head + markdown(pages), encoding="utf-8")

        store = InMemoryAnalysisStore()
        service = AnalysisRunService(
            self.renditions, config_prompt_sets(), self.asker, store, methods=self.methods
        )
        request = AnalysisRunRequest(
            method=AnalysisMethod.RETRIEVAL, properties=[Property.OVERPOTENTIAL], dois=[DOI]
        )
        indexer = RenditionIndexService(self.renditions, self.embedder, self.chunks, WINDOW)

        def run():
            outcome = service.run(request).outcomes[0]
            return outcome.status, outcome.figure_values

        self.assertEqual(run(), ("analysed", False))  # the text of before text versions
        write("320", "text_version: 2")
        self.assertEqual(run(), ("reused", False))
        indexer.index(DOI, Rendition.OCR, overwrite=True)
        self.assertEqual(run(), ("analysed", False))
        write("330", "text_version: 2", "figure_values: 3")
        self.assertEqual(run(), ("reused", False))  # these Chunks have no figure values yet
        indexer.index(DOI, Rendition.OCR, overwrite=True)
        self.assertEqual(run(), ("analysed", True))
        self.assertEqual(run(), ("reused", True))
        self.assertEqual(len({f.text_hash for f in store.findings.values()}), 3)

    def test_a_missing_set_is_created_before_a_stored_finding_is_looked_up(self):
        store = InMemoryAnalysisStore()
        service = AnalysisRunService(
            self.renditions, config_prompt_sets(), self.asker, store, methods=self.methods
        )
        request = AnalysisRunRequest(
            method=AnalysisMethod.RETRIEVAL, properties=[Property.OVERPOTENTIAL], dois=[DOI]
        )
        service.run(request)
        self.chunks.delete_document(DOI)
        self.assertEqual(service.run(request).outcomes[0].status, "reused")
        self.assertEqual(self.chunks.count(DOI, Rendition.OCR, WINDOW_SET), 3)

    def test_run_with_retrieval_keeps_findings_apart_from_prompted(self):
        store = InMemoryAnalysisStore()
        service = AnalysisRunService(
            renditions=self.renditions,
            prompt_sets=config_prompt_sets(),
            asker_factory=self.asker,
            store=store,
            methods=self.methods,
        )
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[DOI])
        prompted = service.run(request)
        retrieval = service.run(request.model_copy(update={"method": AnalysisMethod.RETRIEVAL}))
        self.assertEqual(retrieval.state, "completed")
        self.assertEqual(retrieval.outcomes[0].status, "analysed")
        self.assertNotEqual(prompted.outcomes[0].key, retrieval.outcomes[0].key)
        finding = store.run_findings(retrieval.id)[0]
        self.assertEqual(finding.settings, "top_k=8;chunks=1200/150;embedding=fake-embed")
        self.assertEqual(finding.pages_asked, 1)
        self.assertTrue(finding.reported)

    def test_trial_with_retrieval_lists_chunks(self):
        service = PromptTrialService(
            store=self.renditions,
            prompt_sets=config_prompt_sets(),
            asker_factory=self.asker,
            methods=self.methods,
        )
        result = service.run(
            PromptTrialRequest(
                doi=DOI, property=Property.OVERPOTENTIAL, method=AnalysisMethod.RETRIEVAL
            )
        )
        self.assertTrue(result.retrieved)
        self.assertEqual(result.pages, [])
        self.assertIn("retrieved 3 Chunks", format_trial(result))


class IndexRouteTest(RetrievalFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        main.app.state.workspace = lambda: Workspace(
            source_root=self.root / "data",
            extracted_root=self.root,
            prompt_sets=config_prompt_sets(),
            ground_truth=None,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(self.client, embedder=self.embedder),
            storage=MemoryStorage(chunks=self.chunks),
        )
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def wait_for_index(self, client):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = client.get("/renditions/index/status").json()
            if status["state"] in ("completed", "failed"):
                return status
            time.sleep(0.02)
        raise AssertionError(f"Indexing never finished: {status}")

    def test_index_endpoint_runs_in_background(self):
        with self.http as client:
            response = client.post("/renditions/index", json={"rendition": "ocr"})
            self.assertEqual(response.status_code, 202, response.text)
            status = self.wait_for_index(client)
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["summary"], {"indexed": 1, "skipped": 0, "failed": 0})
        self.assertEqual(status["recent"][0]["chunk_count"], 3)

    def test_index_without_embedding_model_is_502(self):
        workspace = main.app.state.workspace
        main.app.state.workspace = lambda: workspace().replace(models=FakeModels(self.client))
        response = self.http.post("/renditions/index", json={"rendition": "ocr"})
        self.assertEqual(response.status_code, 502, response.text)
        self.assertIn("No embedding model configured", response.json()["detail"])
        self.assertFalse(main.app.state.operations.busy())

    def test_index_is_refused_while_extraction_runs(self):
        main.app.state.operations.status("extraction")["state"] = "running"
        with self.http as client:
            response = client.post("/renditions/index", json={"rendition": "ocr"})
        main.app.state.operations.status("extraction")["state"] = "idle"
        self.assertEqual(response.status_code, 409)
        self.assertIn("Text Extraction", response.json()["detail"])


class FakeSession:
    def __init__(self):
        self.statements = []

    def run(self, statement):
        if statement.startswith("CREATE CONSTRAINT"):
            self.statements.append(statement)
        return FakeResult()


class FakeResult:
    def consume(self):
        return None


class SchemaTest(unittest.TestCase):
    def setUp(self):
        reset_applied()
        self.addCleanup(reset_applied)

    def test_the_constraints_are_applied_once_per_database(self):
        session = FakeSession()
        ensure_schema(session, "bolt://test")
        self.assertEqual(session.statements, list(CONSTRAINTS))

        ensure_schema(session, "bolt://test")
        self.assertEqual(len(session.statements), len(CONSTRAINTS))
        ensure_schema(session, "bolt://other")
        self.assertEqual(len(session.statements), 2 * len(CONSTRAINTS))

    def test_a_connection_can_leave_the_schema_alone(self):
        session = FakeSession()
        connection = Neo4jConnection(uri="bolt://test", password="x", apply_schema=False)
        connection.ensure_schema(session)
        self.assertEqual(session.statements, [])


if __name__ == "__main__":
    unittest.main()
