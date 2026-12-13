import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from service.analysis_store import InMemoryAnalysisStore
from service.chunk_store import InMemoryChunkStore, RenditionChunk
from text_extraction import BatchExtractionReport, ExtractionMethod, FileOutcome
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import LlmModels, MemoryStorage, Neo4jStorage, Workspace

from tests.fakes import BrokenStorage, FakeChatClient, FakeModels, markdown
from tests.test_analysis_run_service import GROUND_TRUTH, reply
from tests.test_corpus_analysis import make_finding, make_run
from tests.test_retrieval import FakeEmbedder


class ClosingStore(InMemoryAnalysisStore):
    def __init__(self):
        super().__init__()
        self.closed = 0

    def close(self):
        self.closed += 1


class ClosingChunks(InMemoryChunkStore):
    def __init__(self):
        super().__init__()
        self.closed = 0

    def close(self):
        self.closed += 1


class WorkspaceFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "data"
        self.source.mkdir()
        (self.source / "10.1039_D3MH02090H.pdf").write_bytes(b"%PDF-1.4 fake")
        self.extracted = self.root / "extracted"
        (self.extracted / "ocr").mkdir(parents=True)
        (self.extracted / "ocr" / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "η = 310 mV"}), encoding="utf-8"
        )
        self.store = ClosingStore()
        self.chunks = ClosingChunks()

    def workspace(self, embedder=None, ground_truth=GROUND_TRUTH, **changes):
        inputs = {"doi_overrides": {}, "storage": MemoryStorage(self.store, self.chunks)}
        return Workspace(
            source_root=self.source,
            extracted_root=self.extracted,
            prompts_dir=self.root / "prompts",
            ground_truth=ground_truth,
            models=FakeModels(FakeChatClient(reply), embedder=embedder),
            **(inputs | changes),
        )


class WorkspaceTest(WorkspaceFixture):
    def test_deleting_a_document_removes_its_chunks_and_outcomes_and_keeps_its_findings(self):
        doi = "10.1039/d3mh02090h"
        chunk = RenditionChunk(doi=doi, rendition=Rendition.OCR, index=0, page=1, text="t",
                               embedding=[1.0])
        self.chunks.replace(doi, "10.1039_D3MH02090H.pdf", Rendition.OCR, [chunk])
        self.store.save_run(make_run("r1", dois=[doi]))
        self.store.save_finding("r1", make_finding(doi, Property.OVERPOTENTIAL, reported=True))
        with self.workspace() as workspace:
            workspace.text_extraction_outcomes().merge(
                BatchExtractionReport(
                    source_dir="s", output_dir="o", started_at="t",
                    outcomes=[FileOutcome(source="10.1039_D3MH02090H.pdf",
                                          method=ExtractionMethod.OCR, status="written")],
                )
            )
            result = workspace.corpus().delete(doi)
            self.assertEqual(workspace.corpus().list_documents().documents, [])
            self.assertEqual(workspace.text_extraction_outcomes().last(), {})
        self.assertEqual((result["chunks_removed"], result["chunk_error"]), (1, None))
        self.assertEqual(self.chunks.index_states(), {})
        self.assertEqual([f.doi for f in self.store.run_findings("r1")], [doi])

    def test_the_document_list_reports_a_chunk_store_that_cannot_be_reached(self):
        listing = self.workspace(storage=BrokenStorage()).corpus().list_documents()
        self.assertEqual(listing.index_error, "neo4j down")
        self.assertEqual(listing.documents[0].renditions["ocr"].indexing.state, "unknown")
        self.assertEqual(listing.documents[0].renditions["ocr"].extraction.state, "exists")

    def test_from_env_reads_folders_overrides_and_ground_truth(self):
        overrides = self.root / "doi_overrides.yaml"
        overrides.write_text("overrides:\n  odd_name: 10.1000/odd\n", encoding="utf-8")
        env = {
            "EXTRACTION_SOURCE_ROOT": str(self.source),
            "EXTRACTION_OUTPUT_ROOT": str(self.extracted),
            "DOI_OVERRIDES_PATH": str(overrides),
            "GROUND_TRUTH_PATH": str(self.root / "missing.xlsx"),
            "PROMPTS_DIR": str(self.root / "prompts"),
        }
        with patch.dict("os.environ", env):
            workspace = Workspace.from_env(llm_client_service=None)
        self.assertEqual(workspace.source_root, self.source.resolve())
        self.assertEqual(workspace.renditions().root, self.extracted.resolve())
        self.assertEqual(workspace.doi_overrides, {"odd_name": "10.1000/odd"})
        self.assertEqual(workspace.prompts_dir, self.root / "prompts")
        self.assertIsNone(workspace.ground_truth)
        corpus = workspace.corpus()
        self.assertEqual(list(corpus.pdfs()), ["10.1039/d3mh02090h"])
        self.assertEqual(corpus.ground_truth_dois, set())

    def test_unreadable_ground_truth_does_not_hide_the_corpus(self):
        broken = self.root / "broken.xlsx"
        broken.write_bytes(b"not a workbook")
        workspace = self.workspace(ground_truth=broken)
        self.assertEqual(list(workspace.corpus().pdfs()), ["10.1039/d3mh02090h"])
        with self.assertRaises(Exception):
            workspace.ground_truth  # noqa: B018 - other callers do see the error

    def test_retrieval_is_optional_unless_required(self):
        workspace = self.workspace(embedder=None)
        methods = workspace.methods()
        methods.check(AnalysisMethod.PROMPTED)
        with self.assertRaises(ValueError):
            methods.check(AnalysisMethod.RETRIEVAL)
        with self.assertRaises(ValueError):
            workspace.methods(retrieval=True)
        self.assertIsNone(workspace.methods(retrieval=False).chunks)

    def test_retrieval_when_configured(self):
        workspace = self.workspace(embedder=FakeEmbedder())
        methods = workspace.methods()
        methods.check(AnalysisMethod.RETRIEVAL)
        self.assertIs(methods.chunks, self.chunks)
        self.assertIs(workspace.indexer().chunks, self.chunks)

    def test_services_share_one_store_and_close_it_once(self):
        with self.workspace(embedder=FakeEmbedder()) as workspace:
            run_service = workspace.analysis_run_service()
            pipeline = workspace.pipeline_service()
            self.assertIs(run_service.store, self.store)
            self.assertIs(pipeline.run_service.store, self.store)
            self.assertIs(workspace.analysis_store(), self.store)
            self.assertEqual(pipeline.source_dir, self.source)
            self.assertIs(pipeline.ground_truth, GROUND_TRUTH)
        self.assertEqual((self.store.closed, self.chunks.closed), (1, 1))

    def test_neo4j_connection_gets_the_workspace_doi_overrides(self):
        given = []

        def connection(doi_overrides):
            given.append(doi_overrides)
            return object()

        workspace = self.workspace(
            doi_overrides={"odd_name": "10.1000/odd"}, storage=Neo4jStorage(connection)
        )
        workspace.chunk_store()
        workspace.analysis_store()

        self.assertEqual(given, [{"odd_name": "10.1000/odd"}] * 2)

    def test_close_without_use_opens_nothing(self):
        workspace = self.workspace()
        workspace.close()
        self.assertEqual((self.store.closed, self.chunks.closed), (0, 0))

    def test_benchmark_needs_ground_truth(self):
        with self.assertRaises(FileNotFoundError):
            self.workspace(ground_truth=None).benchmark_service()

    def test_text_extraction_service_asks_for_ocr_only_when_needed(self):
        workspace = self.workspace()
        self.assertIsNone(workspace.text_extraction_service([ExtractionMethod.PYPDF]).ocr_service)
        with self.assertRaises(ValueError):
            workspace.text_extraction_service([ExtractionMethod.OCR])


class LlmModelsTest(unittest.TestCase):
    def test_chat_url_overrides_registry_and_names_the_registry_default(self):
        registry = type("Registry", (), {"default_model": "registry-default"})()
        models = LlmModels(registry=lambda: registry, chat_url="http://localhost:1235/")
        asker = models.asker(None)
        self.assertEqual(asker.model, "registry-default")
        self.assertEqual(str(asker.client.base_url), "http://localhost:1235/v1/")

    def test_registry_is_only_loaded_when_needed(self):
        def registry():
            raise AssertionError("registry loaded")

        models = LlmModels(registry=registry, chat_url="http://localhost:1235")
        self.assertEqual(models.asker("named").model, "named")


if __name__ == "__main__":
    unittest.main()
