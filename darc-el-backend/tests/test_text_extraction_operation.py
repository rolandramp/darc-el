"""Text Extraction's Background Operation, started without HTTP and run with a recording fake."""

import tempfile
import unittest
from pathlib import Path

import text_extraction
from text_extraction import BatchExtractionRequest, TextExtractionOutcomes
from workspace import MemoryStorage, Workspace

from tests.fakes import FakeModels, RecordingOperation
from tests.test_markdown_extraction_service import build_pdf

DOI_A = "10.1002/adfm.202107862"
DOI_B = "10.1039/d3mh02090h"


class TextExtractionOperationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "data"
        self.extracted = root / "extracted"
        self.source.mkdir()
        (self.source / "10.1002_adfm.202107862.pdf").write_bytes(build_pdf(["Overpotential"]))
        (self.source / "10.1039_D3MH02090H.pdf").write_bytes(build_pdf(["Stability"]))
        self.workspace = Workspace(
            source_root=self.source,
            extracted_root=self.extracted,
            prompts_dir=root / "prompts",
            ground_truth=None,
            doi_overrides={},
            models=FakeModels(client=None),
            storage=MemoryStorage(),
        )

    def launch(self, **request):
        payload = BatchExtractionRequest(methods=["pypdf"], **request)
        return text_extraction.start(payload)(self.workspace)

    def test_setup_describes_the_launch(self):
        launch = self.launch(output_dir="run1")

        out = str((self.extracted / "run1").resolve())
        self.assertEqual(launch.message, "Extraction started.")
        self.assertEqual(
            launch.fields,
            {
                "source_dir": str(self.source.resolve()),
                "output_dir": out,
                "methods": ["pypdf"],
                "dois": [],
                "overwrite": False,
                "done": 0,
                "total": None,
                "recent": [],
                "summary": None,
            },
        )
        self.assertEqual(
            launch.reply,
            {
                "status": "started",
                "source_dir": str(self.source.resolve()),
                "output_dir": out,
                "methods": ["pypdf"],
                "dois": None,
                "overwrite": False,
            },
        )

    def test_work_reports_each_file_and_records_the_outcomes(self):
        operation = RecordingOperation()
        result = self.launch().work(operation)

        self.assertEqual(
            [(i["done"], i["total"], i["current"]) for i in operation.progress_items],
            [
                (1, 2, "pypdf:10.1002_adfm.202107862.pdf"),
                (2, 2, "pypdf:10.1039_D3MH02090H.pdf"),
            ],
        )
        self.assertEqual(operation.progress_items[0]["outcome"]["status"], "written")
        self.assertEqual(result["summary"], {"total": 2, "written": 2, "skipped": 0, "failed": 0})
        self.assertEqual(
            result["message"],
            "2 written, 0 skipped, 0 failed. Full report: "
            f"{self.extracted.resolve() / '_report.json'}",
        )
        self.assertNotIn("state", result)
        self.assertEqual(len(TextExtractionOutcomes(self.extracted.resolve()).last()), 2)
        self.assertTrue((self.extracted / "pypdf" / "10.1039_D3MH02090H.md").is_file())

    def test_only_the_requested_documents_are_extracted(self):
        operation = RecordingOperation()
        launch = self.launch(dois=[DOI_B])
        launch.work(operation)

        self.assertEqual(launch.fields["dois"], [DOI_B])
        self.assertEqual(
            [i["current"] for i in operation.progress_items], ["pypdf:10.1039_D3MH02090H.pdf"]
        )

    def test_a_document_without_a_pdf_is_refused_before_anything_runs(self):
        with self.assertRaisesRegex(ValueError, "No PDF for: 10.9999/none"):
            self.launch(dois=[DOI_A, "10.9999/none"])

    def test_a_missing_source_folder_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            self.launch(source_dir="missing")

    def test_a_folder_outside_its_root_is_refused(self):
        with self.assertRaisesRegex(ValueError, "EXTRACTION_OUTPUT_ROOT"):
            self.launch(output_dir="../outside")

    def test_cancelled_work_stops_after_the_file_it_is_on_and_keeps_its_outcome(self):
        operation = RecordingOperation(cancel_after=1)
        result = self.launch().work(operation)

        self.assertEqual(len(operation.progress_items), 1)
        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(result["summary"]["written"], 1)
        self.assertTrue(result["message"].startswith("Cancelled after 1 of 2: 1 written"))
        self.assertFalse((self.extracted / "pypdf" / "10.1039_D3MH02090H.md").exists())
        self.assertEqual(
            list(TextExtractionOutcomes(self.extracted.resolve()).last()),
            [("10.1002_adfm.202107862.pdf", "pypdf")],
        )

    def test_cancelling_during_the_last_file_completes_normally(self):
        result = self.launch().work(RecordingOperation(cancel_after=2))
        self.assertNotIn("state", result)


if __name__ == "__main__":
    unittest.main()
