import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

ocr_request = importlib.import_module("text_extraction")
main = importlib.import_module("main")
backend_version = importlib.import_module("infra.version").backend_version

LLM_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"
# The repository's registry, without whatever keys this machine's secrets file holds.
NO_SECRETS = Path(__file__).resolve().parent / "no_llm_secrets.yaml"
LlmRegistryFile = importlib.import_module("infra.llm_registry").LlmRegistryFile


class MainOrchestrationTests(unittest.TestCase):
    def setUp(self):
        registry_file = LlmRegistryFile(LLM_CONFIG_PATH, secrets_path=NO_SECRETS)
        main.initialize_app_state(main.app, registry_file)
        # No real network: every Provider answers with one listed model.
        main.app.state.llm_probe_transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"id": "listed"}]})
        )

    @patch("main.load_dotenv")
    def test_service_health_endpoint_is_served(self, load_dotenv_mock):
        main.app.state.service_health_transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json={"status": "ok"})
        )
        with TestClient(main.app) as client:
            response = client.get("/services/health")

        self.assertEqual(response.status_code, 200)
        services = response.json()["services"]
        self.assertEqual(len(services), 8)
        self.assertEqual(services[0]["name"], "Backend API")

    @patch("main.load_dotenv")
    def test_ocr_texts_in_the_old_place_are_warned_about_at_startup(self, load_dotenv_mock):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "ocr").mkdir()
            (Path(folder) / "ocr" / "10.1000_x.md").write_text("old", encoding="utf-8")
            with (
                patch.dict(os.environ, {"EXTRACTION_OUTPUT_ROOT": folder}),
                self.assertLogs("main", "WARNING") as logs,
                TestClient(main.app),
            ):
                pass
        self.assertIn("1 OCR texts", logs.output[0])

    @patch("main.load_dotenv")
    def test_health_endpoint_returns_ok(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/health")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "version": backend_version()})
        self.assertRegex(response.json()["version"], r"^\d+\.\d+\.\d+")

    @patch("main.load_dotenv")
    def test_upload_status_endpoint_reports_idle_before_upload(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/upload/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["state"], "idle")

    @patch("main.load_dotenv")
    def test_llm_status_endpoint_exposes_client_configuration(self, load_dotenv_mock):
        with TestClient(main.app) as client:
            response = client.get("/llm/status")

        load_dotenv_mock.assert_called_once()
        self.assertEqual(response.status_code, 200)

        payload = response.json()
        self.assertEqual(
            payload["default_model"], "mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M"
        )
        self.assertEqual(payload["ocr_model"], "ATH-MaaS/OvisOCR3-GGUF:Q4_K_M")
        for name in ("llama_cpp", "llama_cpp_embed", "ollama", "openai", "anthropic"):
            self.assertIn(name, payload["providers"])
        self.assertEqual(payload["providers"]["llama_cpp"]["state"], "available")
        self.assertIn("base_url", payload["providers"]["ollama"])
        self.assertNotIn("gpt-4", payload["models"])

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

        with patch("text_extraction.OcrService", return_value=ocr_service):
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
            ocr_request.UnsupportedOcrInputError("Unsupported OCR input: application/zip"),
        ]

        with patch("text_extraction.OcrService", return_value=ocr_service):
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
                main.require_env("NEO4J_PASS")

        self.assertEqual(exc.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
