import importlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

workspace = importlib.import_module("service.workspace")
api_module = importlib.import_module("api")
extraction = importlib.import_module("core.extraction")
main = importlib.import_module("main")

LLM_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"


def wait_for_state(client, states, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get("/extract/status").json()
        if payload["state"] in states:
            return payload
        time.sleep(0.02)
    raise AssertionError(f"extraction never reached {states}: {payload}")


class ExtractRouteTests(unittest.TestCase):
    def setUp(self):
        registry_config = main.load_llm_registry_config(str(LLM_CONFIG_PATH))
        api_module.initialize_app_state(main.app, registry_config)

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source_root = Path(temp.name) / "data"
        self.output_root = Path(temp.name) / "extracted"
        self.source_root.mkdir()
        env_patcher = patch.dict(
            "os.environ",
            {
                "EXTRACTION_SOURCE_ROOT": str(self.source_root),
                "EXTRACTION_OUTPUT_ROOT": str(self.output_root),
            },
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        dotenv_patcher = patch("main.load_dotenv")
        dotenv_patcher.start()
        self.addCleanup(dotenv_patcher.stop)

        self.service = MagicMock()
        self.service.extract_directory.side_effect = self._fake_extract
        service_patcher = patch.object(
            workspace, "MarkdownExtractionService", return_value=self.service
        )
        self.service_class = service_patcher.start()
        self.addCleanup(service_patcher.stop)
        self.release = threading.Event()
        self.release.set()

    def _fake_extract(self, source_dir, output_dir, methods, overwrite, on_progress):
        self.release.wait(timeout=5)
        outcome = extraction.FileOutcome(
            source="paper.pdf", method=methods[0], status="written", output_path="x"
        )
        on_progress(outcome, 1, 1)
        return extraction.BatchExtractionReport(
            source_dir=str(source_dir),
            output_dir=str(output_dir),
            started_at="t",
            finished_at="t",
            total=1,
            outcomes=[outcome],
        )

    def test_status_is_idle_before_any_job(self):
        with TestClient(main.app) as client:
            self.assertEqual(client.get("/extract/status").json()["state"], "idle")

    def test_batch_runs_in_background_and_reports_completion(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/extract/batch", json={"output_dir": "run1", "methods": ["pypdf"]}
            )
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["methods"], ["pypdf"])

            status = wait_for_state(client, {"completed", "failed"})

        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["summary"]["written"], 1)
        self.assertEqual(status["done"], 1)
        args = self.service.extract_directory.call_args.args
        self.assertEqual(args[0], self.source_root.resolve())
        self.assertEqual(args[1], (self.output_root / "run1").resolve())
        self.assertEqual(args[2], [extraction.ExtractionMethod.PYPDF])
        self.assertFalse(args[3])
        # No OCR requested, so no OCR service is built.
        self.assertIsNone(self.service_class.call_args.kwargs["ocr_service"])

    def test_second_job_is_rejected_while_running(self):
        self.release.clear()
        with TestClient(main.app) as client:
            first = client.post("/extract/batch", json={"output_dir": "run1"})
            second = client.post("/extract/batch", json={"output_dir": "run2"})
            self.release.set()
            wait_for_state(client, {"completed", "failed"})

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 409)

    def test_paths_escaping_the_roots_are_rejected(self):
        with TestClient(main.app) as client:
            bad_output = client.post("/extract/batch", json={"output_dir": "../outside"})
            bad_source = client.post(
                "/extract/batch", json={"output_dir": "ok", "source_dir": "../../etc"}
            )

        self.assertEqual(bad_output.status_code, 400)
        self.assertEqual(bad_source.status_code, 400)
        self.service.extract_directory.assert_not_called()

    def test_missing_source_folder_is_rejected(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/extract/batch", json={"output_dir": "ok", "source_dir": "missing"}
            )

        self.assertEqual(response.status_code, 400)

    def test_failed_job_is_reported(self):
        self.service.extract_directory.side_effect = RuntimeError("disk full")
        with TestClient(main.app) as client:
            client.post("/extract/batch", json={"output_dir": "run1"})
            status = wait_for_state(client, {"completed", "failed"})

        self.assertEqual(status["state"], "failed")
        self.assertIn("disk full", status["message"])


if __name__ == "__main__":
    unittest.main()
