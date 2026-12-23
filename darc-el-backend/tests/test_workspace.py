import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import InMemoryAnalysisStore
from corpus import SourceText
from indexing import ChunkVersions, InMemoryChunkStore, RenditionChunk
from infra.errors import NotConfigured
from text_extraction import BatchExtractionReport, ExtractionMethod, FileOutcome
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import LlmModels, MemoryStorage, Neo4jStorage, Workspace

from tests.fakes import (
    CHAT_PARAMETERS,
    CHUNK_VERSIONS,
    WINDOW,
    WINDOW_SET,
    BrokenStorage,
    FakeChatClient,
    FakeModels,
    InMemoryPromptSetRepository,
    config_prompt_sets,
    markdown,
    parameter_registry,
    prompts_with_few_shot,
)
from tests.paths import REPO_ROOT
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


class ClosingPromptSets(InMemoryPromptSetRepository):
    def __init__(self, seed_dir=None):
        super().__init__(seed_dir=seed_dir)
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
        (self.extracted / "ocr" / "plain").mkdir(parents=True)
        (self.extracted / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "η = 310 mV"}), encoding="utf-8"
        )
        self.store = ClosingStore()
        self.chunks = ClosingChunks()

    def workspace(self, embedder=None, ground_truth=GROUND_TRUTH, **changes):
        inputs = {
            "doi_overrides": {},
            "chunk_versions": CHUNK_VERSIONS,
            "storage": MemoryStorage(self.store, self.chunks),
            "prompt_sets": config_prompt_sets(),
        }
        return Workspace(
            source_root=self.source,
            extracted_root=self.extracted,
            ground_truth=ground_truth,
            models=FakeModels(FakeChatClient(reply), embedder=embedder),
            **(inputs | changes),
        )


class WorkspaceTest(WorkspaceFixture):
    def test_deleting_a_document_removes_its_chunks_and_outcomes_and_keeps_its_findings(self):
        doi = "10.1039/d3mh02090h"
        chunk = RenditionChunk(
            doi=doi, rendition=Rendition.OCR, index=0, page=1, text="t", embedding=[1.0]
        )
        self.chunks.replace(
            doi, "10.1039_D3MH02090H.pdf", Rendition.OCR, WINDOW_SET, [chunk], SourceText()
        )
        self.store.save_run(make_run("r1", dois=[doi]))
        self.store.save_finding("r1", make_finding(doi, Property.OVERPOTENTIAL, reported=True))
        with self.workspace() as workspace:
            workspace.text_extraction_outcomes().merge(
                BatchExtractionReport(
                    source_dir="s",
                    output_dir="o",
                    started_at="t",
                    outcomes=[
                        FileOutcome(
                            source="10.1039_D3MH02090H.pdf",
                            method=ExtractionMethod.OCR,
                            status="written",
                        )
                    ],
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
            "CHUNKING_PATH": str(REPO_ROOT / "config" / "chunking.yaml"),
            "GROUND_TRUTH_PATH": str(self.root / "missing.xlsx"),
        }
        with patch.dict("os.environ", env):
            workspace = Workspace.from_env(llm_client_service=None)
        self.assertEqual(workspace.source_root, self.source.resolve())
        self.assertEqual(workspace.renditions().root, self.extracted.resolve())
        self.assertEqual(workspace.doi_overrides, {"odd_name": "10.1000/odd"})
        self.assertEqual(workspace.chunk_versions.get().name, "window-1200-150")
        self.assertIsNone(workspace.ground_truth)
        corpus = workspace.corpus()
        self.assertEqual(list(corpus.pdfs()), ["10.1039/d3mh02090h"])
        self.assertEqual(corpus.ground_truth_dois, set())

    def test_the_default_chunk_version_is_indexed_and_recorded(self):
        structure = WINDOW.model_copy(update={"name": "s", "cutter": "structure", "size": 900})
        versions = ChunkVersions(default="s", versions={"s": structure})
        workspace = self.workspace(embedder=FakeEmbedder(), chunk_versions=versions)
        self.assertEqual(workspace.indexer().version, structure)
        settings = workspace.methods().settings(AnalysisMethod.RETRIEVAL)
        self.assertIn("chunks=structure;revision=1;size=900;", settings)

    def test_the_document_list_shows_the_default_versions_state_and_the_other_sets(self):
        structure = WINDOW.model_copy(update={"name": "s", "cutter": "structure"})
        versions = ChunkVersions(default="s", versions={"s": structure, WINDOW.name: WINDOW})
        doi = "10.1039/d3mh02090h"
        self.workspace(embedder=FakeEmbedder()).indexer().index(doi, Rendition.OCR)

        def ocr():
            workspace = self.workspace(embedder=FakeEmbedder(), chunk_versions=versions)
            return workspace.corpus().list_documents().documents[0].renditions["ocr"]

        self.assertEqual(ocr().indexing.state, "not_indexed")
        self.assertEqual(
            [(s.chunk_version, s.state) for s in ocr().other_chunk_sets],
            [("window-1200-150", "indexed")],
        )
        self.workspace(embedder=FakeEmbedder(), chunk_versions=versions).indexer().index(
            doi, Rendition.OCR
        )
        self.assertEqual(ocr().indexing.state, "indexed")
        self.assertEqual(len(ocr().other_chunk_sets), 1)

    def test_without_an_embedding_model_the_indexing_state_is_unknown_and_says_why(self):
        listing = self.workspace(embedder=None).corpus().list_documents()
        self.assertIn("No embedding model configured", listing.index_error)
        self.assertEqual(listing.documents[0].renditions["ocr"].indexing.state, "unknown")

    def test_an_invalid_chunk_versions_file_stops_only_retrieval_and_says_why(self):
        workspace = self.workspace(
            embedder=FakeEmbedder(), chunk_versions=self.root / "missing.yaml"
        )
        methods = workspace.methods()
        methods.check(AnalysisMethod.PROMPTED)
        with self.assertRaisesRegex(NotConfigured, "missing.yaml"):
            methods.check(AnalysisMethod.RETRIEVAL)
        with self.assertRaisesRegex(NotConfigured, "missing.yaml"):
            workspace.indexer()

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
            pipeline = workspace.pipeline()
            self.assertIs(run_service.store, self.store)
            self.assertIs(pipeline.analysis_runs.store, self.store)
            self.assertIs(workspace.analysis_store(), self.store)
            self.assertEqual(pipeline.corpus.source_root, self.source)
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
        workspace.replace(prompt_sets=None).prompt_set_repository()

        self.assertEqual(given, [{"odd_name": "10.1000/odd"}] * 3)

    def test_services_share_one_prompt_set_repository_from_the_storage_and_close_it_once(self):
        prompt_sets = ClosingPromptSets()
        storage = MemoryStorage(self.store, self.chunks, prompt_sets=lambda overrides: prompt_sets)
        with self.workspace(storage=storage, prompt_sets=None) as workspace:
            self.assertIs(workspace.analysis_run_service().prompt_sets, prompt_sets)
            self.assertIs(workspace.prompt_trial_service().prompt_sets, prompt_sets)
            self.assertIs(workspace.prompt_set_repository(), prompt_sets)
        self.assertEqual(prompt_sets.closed, 1)

    def test_a_given_prompt_set_repository_is_used_and_left_open(self):
        prompt_sets = ClosingPromptSets()
        with self.workspace(prompt_sets=prompt_sets) as workspace:
            self.assertIs(workspace.analysis_run_service().prompt_sets, prompt_sets)
        self.assertEqual(prompt_sets.closed, 0)

    def test_memory_storage_without_prompt_sets_is_not_configured(self):
        workspace = self.workspace(prompt_sets=None)
        with self.assertRaises(NotConfigured):
            workspace.analysis_run_service()

    def test_few_shot_dois_come_from_the_latest_prompt_sets(self):
        seeds = prompts_with_few_shot(self.root / "seeds", "10.1000/Few.Shot")
        workspace = self.workspace(prompt_sets=InMemoryPromptSetRepository(seed_dir=seeds))
        self.assertIn("10.1000/few.shot", workspace.few_shot_dois())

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
        for method in (ExtractionMethod.OCR, ExtractionMethod.OCR_FIGURES):
            with self.subTest(method), self.assertRaises(ValueError):
                workspace.text_extraction_service([method])


def sent(asker):
    asker.ask(_overpotential_prompt_set(), "text")
    return asker.client.calls[-1]


def _overpotential_prompt_set():
    from analysis import PromptSet

    return PromptSet(
        property=Property.OVERPOTENTIAL, version=1, instructions="Find it.", examples=[]
    )


class LlmModelsTest(unittest.TestCase):
    def test_the_asker_sends_the_registry_parameters_of_the_model(self):
        registry, _ = parameter_registry()
        models = LlmModels(lambda: registry)
        payload = sent(models.asker(None))
        self.assertEqual(
            (payload["model"], payload["temperature"], payload["max_tokens"]), ("chat-a", 0.3, 777)
        )
        self.assertNotIn("response_format", payload)
        self.assertEqual((payload["top_p"], payload["reasoning_effort"]), (0.8, "high"))
        payload = sent(models.asker("chat-b"))
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (1.5, 99))
        self.assertIn("response_format", payload)
        self.assertNotIn("top_p", payload)
        self.assertNotIn("reasoning_effort", payload)

    def test_the_asker_takes_the_sampling_parameters_and_timeout_of_the_registry(self):
        parameters = CHAT_PARAMETERS | {
            "seed": 3,
            "presence_penalty": 0.0,
            "top_k": 40,
            "request_timeout": 75,
        }
        registry, _ = parameter_registry(
            sampled={"provider": "local", "role": "chat", "parameters": parameters}
        )
        payload = sent(LlmModels(lambda: registry).asker("sampled"))
        self.assertEqual((payload["seed"], payload["presence_penalty"]), (3, 0.0))
        self.assertEqual(payload["extra_body"], {"top_k": 40})
        self.assertEqual(payload["timeout"].read, 75)

    def test_a_role_less_model_without_chat_parameters_is_refused(self):
        registry, _ = parameter_registry()
        with self.assertRaisesRegex(ValueError, "model 'bare' has no chat parameters"):
            LlmModels(lambda: registry).asker("bare")

    def test_chat_url_reads_the_parameters_of_the_model_it_records(self):
        registry, _ = parameter_registry()
        url_client = FakeChatClient(lambda messages, n: {"reported": False, "values": []})
        with patch("workspace._url_client", return_value=url_client) as built:
            models = LlmModels(lambda: registry, chat_url="http://localhost:1235/")
            payload = sent(models.asker(None))
            self.assertEqual(
                (payload["model"], payload["temperature"], payload["max_tokens"]),
                ("chat-a", 0.3, 777),
            )
            self.assertEqual((payload["top_p"], payload["reasoning_effort"]), (0.8, "high"))
            payload = sent(models.asker("chat-b"))
            self.assertEqual((payload["model"], payload["max_tokens"]), ("chat-b", 99))
            self.assertNotIn("top_p", payload)
        built.assert_called_once_with("http://localhost:1235/", traced=True, client_retries=False)

    def test_ocr_takes_the_registry_parameters_of_the_default_ocr_model(self):
        registry, _ = parameter_registry()
        ocr = LlmModels(lambda: registry).ocr()
        self.assertEqual(
            (ocr.model_name, ocr.temperature, ocr.max_tokens, ocr.request_timeout),
            ("ocr-a", 0.1, 5000, 42),
        )

    def test_ocr_url_reads_the_registry_parameters_too(self):
        registry, _ = parameter_registry()
        with patch("workspace._url_client", return_value="url-client"):
            ocr = LlmModels(lambda: registry, ocr_url="http://localhost:8082").ocr()
        self.assertEqual(ocr.client, "url-client")
        self.assertEqual(
            (ocr.model_name, ocr.temperature, ocr.max_tokens, ocr.request_timeout),
            ("ocr-a", 0.1, 5000, 42),
        )

    def test_without_a_default_ocr_model_ocr_is_not_configured(self):
        registry, _ = parameter_registry()
        registry.ocr_model = ""
        with self.assertRaisesRegex(ValueError, "no default OCR model"):
            LlmModels(lambda: registry).ocr()


if __name__ == "__main__":
    unittest.main()
