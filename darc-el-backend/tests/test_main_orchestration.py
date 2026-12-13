import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

api_routes = importlib.import_module("api.routes")
api_module = importlib.import_module("api")
ocr_request = importlib.import_module("core.ocr_request")
main = importlib.import_module("main")
backend_version = importlib.import_module("core.version").backend_version
NotConfigured = importlib.import_module("core.errors").NotConfigured

LLM_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"


class MainOrchestrationTests(unittest.TestCase):
    def setUp(self):
        registry_config = main.load_llm_registry_config(str(LLM_CONFIG_PATH))
        api_module.initialize_app_state(main.app, registry_config)
        # Search tests must not reach the real embed server.
        self.embedding_service = MagicMock()
        self.embedding_service.model_name = "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0"
        embedding_patcher = patch.object(
            api_routes, "EmbeddingService", return_value=self.embedding_service
        )
        self.embedding_service_class = embedding_patcher.start()
        self.addCleanup(embedding_patcher.stop)

    @patch("main.load_dotenv")
    def test_health_endpoint_returns_ok(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/health")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "version": backend_version()})
        self.assertRegex(response.json()["version"], r"^\d+\.\d+\.\d+")

    @patch("main.load_dotenv")
    def test_status_endpoint_reports_idle_before_download(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/status")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["state"], "idle")
        self.assertIsNone(payload["item_count"])

    @patch("main.load_dotenv")
    def test_download_endpoint_uses_service_and_updates_status(self, load_dotenv_mock):
        service_instance = MagicMock()
        service_instance.library_id = "library-id"
        service_instance.library_type = "group"
        service_instance.download_items.return_value = [
            {"data": {"itemType": "book", "key": "ABC", "title": "Demo"}}
        ]

        with patch.object(
            api_routes.ZoteroDownloadService,
            "from_download_request",
            return_value=(service_instance, "output.json"),
        ) as from_request_mock:
            with TestClient(main.app) as client:
                response = client.post("/download")

        load_dotenv_mock.assert_called_once()
        from_request_mock.assert_called_once_with(None)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["item_count"], 1)
        self.assertEqual(payload["items"], service_instance.download_items.return_value)
        service_instance.download_items.assert_called_once_with()
        service_instance.save_items_to_file.assert_called_once_with(
            service_instance.download_items.return_value, "output.json"
        )

        status_response = None
        with TestClient(main.app) as client:
            status_response = client.get("/status")

        self.assertEqual(status_response.status_code, 200)
        status_payload = status_response.json()
        self.assertEqual(status_payload["state"], "completed")
        self.assertEqual(status_payload["item_count"], 1)

    @patch("main.load_dotenv")
    def test_download_endpoint_rejects_missing_credentials(self, load_dotenv_mock):
        with patch.object(
            api_routes.ZoteroDownloadService,
            "from_download_request",
            side_effect=ValueError("Missing Zotero library ID"),
        ):
            with TestClient(main.app) as client:
                response = client.post("/download")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Missing Zotero library ID")

    @patch("main.load_dotenv")
    def test_search_endpoint_embeds_query_and_returns_chunks(self, load_dotenv_mock):
        self.embedding_service.embed_query.return_value = [0.1, 0.2]
        document_service = MagicMock()
        document_service.search_chunks.return_value = [
            {"file_name": "a.pdf", "chunk_index": 0, "text": "Alpha", "score": 0.9}
        ]

        with patch.object(api_routes, "DocumentService", return_value=document_service):
            with TestClient(main.app) as client:
                response = client.post("/search", json={"query": " graphs ", "top_k": 3})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["query"], "graphs")
        self.assertEqual(payload["results"][0]["file_name"], "a.pdf")
        self.embedding_service.embed_query.assert_called_once_with("graphs")
        document_service.search_chunks.assert_called_once_with([0.1, 0.2], 3)
        self.embedding_service_class.assert_called_with(
            llm_client_service=main.app.state.llm_client_service
        )

    @patch("main.load_dotenv")
    def test_search_endpoint_rejects_blank_query(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.post("/search", json={"query": "   "})

        self.assertEqual(response.status_code, 400)
        self.embedding_service.embed_query.assert_not_called()

    @patch("main.load_dotenv")
    def test_search_endpoint_reports_embedding_failure(self, load_dotenv_mock):
        self.embedding_service.embed_query.side_effect = RuntimeError("Connection refused")

        with TestClient(main.app) as client:
            response = client.post("/search", json={"query": "graphs"})

        self.assertEqual(response.status_code, 502)
        self.assertIn("Query embedding failed", response.json()["detail"])

    @patch("main.load_dotenv")
    def test_search_store_value_error_is_502(self, load_dotenv_mock):
        self.embedding_service.embed_query.return_value = [0.1, 0.2]
        document_service = MagicMock()
        document_service.search_chunks.side_effect = ValueError("vector size mismatch")

        with patch.object(api_routes, "DocumentService", return_value=document_service):
            with TestClient(main.app) as client:
                response = client.post("/search", json={"query": "graphs"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "Vector search failed: vector size mismatch")

    @patch("main.load_dotenv")
    def test_search_without_embedding_model_is_502(self, load_dotenv_mock):
        self.embedding_service_class.side_effect = NotConfigured("No embedding model configured")

        with TestClient(main.app) as client:
            response = client.post("/search", json={"query": "graphs"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "No embedding model configured")

    @patch("main.load_dotenv")
    def test_llm_status_endpoint_exposes_client_configuration(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/llm/status")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)

        payload = response.json()
        self.assertIn(payload["default_provider"], ["ollama", "llama_cpp"])
        self.assertIn("providers", payload)
        self.assertIn("models", payload)
        self.assertIn("default_model", payload)
        self.assertIn("ollama", payload["providers"])
        self.assertIn("llama_cpp", payload["providers"])
        self.assertIn("openrouter", payload["providers"])
        self.assertIn("default_model", payload["providers"]["ollama"])
        self.assertIn("base_url", payload["providers"]["ollama"])
        self.assertIn("initialized", payload["providers"]["ollama"])

    @patch("main.load_dotenv")
    def test_default_model_prompt_endpoint_returns_generated_text(self, load_dotenv_mock):
        llm_client_service = MagicMock()
        llm_client_service.default_model = "demo-model"
        llm_client_service.default_provider = "ollama"

        completion_message = MagicMock()
        completion_message.content = "Generated answer"
        completion_choice = MagicMock()
        completion_choice.message = completion_message
        completion = MagicMock()
        completion.choices = [completion_choice]

        client = MagicMock()
        client.chat.completions.create.return_value = completion
        llm_client_service.get_client.return_value = client

        with TestClient(main.app) as test_client:
            test_client.app.state.llm_client_service = llm_client_service
            response = test_client.post(
                "/llm/default-model",
                json={
                    "prompt": "Summarize this",
                    "system_prompt": "Be concise",
                    "temperature": 0.2,
                },
            )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["model"], "demo-model")
        self.assertEqual(payload["provider"], "ollama")
        self.assertEqual(payload["response"], "Generated answer")

        llm_client_service.get_client.assert_called_once_with(model_name="demo-model")
        client.chat.completions.create.assert_called_once()

    @patch("main.load_dotenv")
    def test_default_model_prompt_endpoint_rejects_blank_prompt(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.post(
                "/llm/default-model",
                json={"prompt": "   "},
            )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "prompt must not be empty")

    @patch("main.load_dotenv")
    def test_ocr_endpoint_returns_per_page_results(self, load_dotenv_mock):
        ocr_result = ocr_request.OcrDocumentResult(
            file_name="paper.pdf",
            source_type="pdf",
            mode=ocr_request.OcrMode.MARKDOWN,
            model="ATH-MaaS/OvisOCR3-GGUF:Q4_K_M",
            page_count=2,
            pages=[
                ocr_request.OcrPageResult(
                    page_number=1,
                    text="# Page one",
                    finish_reason="stop",
                    image_tokens=576,
                ),
                ocr_request.OcrPageResult(
                    page_number=2,
                    text="# Page two",
                    finish_reason="stop",
                    image_tokens=600,
                ),
            ],
            text="# Page one\n\n# Page two",
        )

        ocr_service = MagicMock()
        ocr_service.model_name = "ATH-MaaS/OvisOCR3-GGUF:Q4_K_M"
        ocr_service.ocr_document.return_value = ocr_result

        with patch("service.ocr_service.OcrService", return_value=ocr_service):
            with TestClient(main.app) as client:
                response = client.post(
                    "/ocr",
                    files=[("files", ("paper.pdf", b"%PDF-1.7", "application/pdf"))],
                    data={"mode": "markdown"},
                )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["mode"], "markdown")
        self.assertEqual(payload["completed_count"], 1)
        self.assertEqual(payload["failed_count"], 0)
        self.assertEqual(payload["results"][0]["page_count"], 2)
        self.assertEqual(
            [page["page_number"] for page in payload["results"][0]["pages"]],
            [1, 2],
        )
        self.assertEqual(payload["results"][0]["text"], "# Page one\n\n# Page two")

        call_kwargs = ocr_service.ocr_document.call_args.kwargs
        self.assertEqual(call_kwargs["file_name"], "paper.pdf")
        self.assertEqual(call_kwargs["mode"], ocr_request.OcrMode.MARKDOWN)

    @patch("main.load_dotenv")
    def test_ocr_endpoint_reports_partial_failure(self, load_dotenv_mock):
        ocr_result = ocr_request.OcrDocumentResult(
            file_name="good.png",
            source_type="image",
            mode=ocr_request.OcrMode.PLAIN,
            model="ATH-MaaS/OvisOCR3-GGUF:Q4_K_M",
            page_count=1,
            pages=[ocr_request.OcrPageResult(page_number=1, text="hi")],
            text="hi",
        )

        ocr_service = MagicMock()
        ocr_service.model_name = "ATH-MaaS/OvisOCR3-GGUF:Q4_K_M"
        ocr_service.ocr_document.side_effect = [
            ocr_result,
            api_routes.UnsupportedOcrInputError("Unsupported OCR input: application/zip"),
        ]

        with patch("service.ocr_service.OcrService", return_value=ocr_service):
            with TestClient(main.app) as client:
                response = client.post(
                    "/ocr",
                    files=[
                        ("files", ("good.png", b"png", "image/png")),
                        ("files", ("bad.zip", b"zip", "application/zip")),
                    ],
                    data={"mode": "plain"},
                )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "partial")
        self.assertEqual(payload["completed_count"], 1)
        self.assertEqual(payload["failed_count"], 1)
        self.assertEqual(payload["results"][1]["status"], "error")
        self.assertIn("Unsupported OCR input", payload["results"][1]["error"])

    @patch("main.load_dotenv")
    def test_ocr_endpoint_requires_schema_for_kie_schema_mode(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.post(
                "/ocr",
                files=[("files", ("paper.pdf", b"%PDF-1.7", "application/pdf"))],
                data={"mode": "kie_schema"},
            )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 422)
        self.assertIn("schema_json", response.json()["detail"])

    @patch("main.load_dotenv")
    def test_ocr_endpoint_rejects_unknown_mode(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.post(
                "/ocr",
                files=[("files", ("paper.pdf", b"%PDF-1.7", "application/pdf"))],
                data={"mode": "figure_captioning"},
            )

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 422)

    def test_require_env_exits_when_missing(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(SystemExit) as exc:
                main.require_env("ZOTERO_LIBRARY_ID")

        self.assertEqual(exc.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
