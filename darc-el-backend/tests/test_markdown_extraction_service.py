import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.fakes import answer_timeout, connect_timeout, unreachable
from tests.typed import present

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

extraction = importlib.import_module("text_extraction")
ocr_request = importlib.import_module("text_extraction")
pdf_pages = importlib.import_module("text_extraction")
markdown_module = importlib.import_module("text_extraction")

ExtractionMethod = extraction.ExtractionMethod
MarkdownExtractionService = markdown_module.MarkdownExtractionService


def build_pdf(page_texts: list[str]) -> bytes:
    """Minimal valid PDF with one line of Helvetica text per page."""
    page_count = len(page_texts)
    font_id = 3 + 2 * page_count
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            "<< /Type /Pages /Kids ["
            + " ".join(f"{3 + 2 * i} 0 R" for i in range(page_count))
            + f"] /Count {page_count} >>"
        ).encode(),
    ]
    for index, text in enumerate(page_texts):
        content_id = 4 + 2 * index
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(output)


def fake_ocr_service(page_texts: list[str]) -> MagicMock:
    service = MagicMock()
    service.ocr_document.side_effect = lambda file_name, **_: ocr_request.OcrDocumentResult(
        file_name=file_name,
        source_type="pdf",
        mode=ocr_request.OcrMode.MARKDOWN,
        model="ATH-MaaS/OvisOCR3-GGUF:Q4_K_M",
        page_count=len(page_texts),
        pages=[
            ocr_request.OcrPageResult(page_number=index, text=text)
            for index, text in enumerate(page_texts, start=1)
        ],
    )
    return service


class ExtractPdfPagesTests(unittest.TestCase):
    def test_returns_text_per_page(self):
        data = build_pdf(["Overpotential page", "Stability page"])
        metadata, pages = pdf_pages.read_pdf_pages(data)

        self.assertEqual(metadata["page_count"], 2)
        self.assertEqual([page.strip() for page in pages], ["Overpotential page", "Stability page"])

    def test_page_over_a_pypdf_limit_reads_as_empty_and_keeps_the_others(self):
        data = build_pdf(["Overpotential page", "Stability page"])
        # A budget of 1 token is too small for any page's content stream.
        with (
            patch.dict("os.environ", {"PDF_STREAM_PARSING_MAX_TOKENS": "1"}),
            self.assertLogs("text_extraction.pdf_pages", level="WARNING") as logs,
        ):
            metadata, pages = pdf_pages.read_pdf_pages(data)

        self.assertEqual(metadata["page_count"], 2)
        self.assertEqual(pages, ["", ""])
        self.assertIn("page 1", logs.output[0])


class MarkdownExtractionServiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "data"
        self.out = self.root / "out"
        self.source.mkdir()
        (self.source / "b_paper.pdf").write_bytes(build_pdf(["Second paper"]))
        (self.source / "a_paper.PDF").write_bytes(build_pdf(["Overpotential page", "Stability"]))
        (self.source / "notes.txt").write_text("not a pdf", encoding="utf-8")

    def test_pypdf_writes_markdown_with_frontmatter_and_page_headings(self):
        service = MarkdownExtractionService()

        report = service.extract_directory(self.source, self.out, [ExtractionMethod.PYPDF])

        self.assertEqual(report.summary(), {"total": 2, "written": 2, "skipped": 0, "failed": 0})
        self.assertEqual([o.source for o in report.outcomes], ["a_paper.PDF", "b_paper.pdf"])
        markdown = (self.out / "pypdf" / "a_paper.md").read_text(encoding="utf-8")
        self.assertTrue(markdown.startswith('---\nsource: "a_paper.PDF"\nmethod: "pypdf"\n'))
        self.assertIn("page_count: 2", markdown)
        self.assertIn("\ntext_version: 2\n", markdown)
        self.assertIn("# a_paper\n", markdown)
        self.assertIn("## Page 1\n\nOverpotential page", markdown)
        self.assertIn("## Page 2\n\nStability", markdown)

    def test_ocr_uses_markdown_mode_and_records_model(self):
        ocr = fake_ocr_service(["# Heading\n\n\n\nBody text"])
        service = MarkdownExtractionService(ocr_service=ocr)

        service.extract_directory(self.source, self.out, [ExtractionMethod.OCR])

        self.assertEqual(ocr.ocr_document.call_args.kwargs["mode"], ocr_request.OcrMode.MARKDOWN)
        markdown = (self.out / "ocr" / "plain" / "b_paper.md").read_text(encoding="utf-8")
        self.assertIn('method: "ocr"', markdown)
        self.assertIn('model: "ATH-MaaS/OvisOCR3-GGUF:Q4_K_M"', markdown)
        self.assertIn("## Page 1\n\n# Heading\n\nBody text", markdown)

    def test_both_methods_run_pypdf_first(self):
        service = MarkdownExtractionService(ocr_service=fake_ocr_service(["text"]))

        report = service.extract_directory(
            self.source, self.out, [ExtractionMethod.OCR, ExtractionMethod.PYPDF]
        )

        self.assertEqual(
            [o.method for o in report.outcomes],
            [ExtractionMethod.PYPDF] * 2 + [ExtractionMethod.OCR] * 2,
        )
        self.assertTrue((self.out / "pypdf" / "b_paper.md").exists())
        self.assertTrue((self.out / "ocr" / "plain" / "b_paper.md").exists())

    def test_existing_files_are_skipped_unless_overwrite(self):
        target = self.out / "pypdf" / "a_paper.md"
        target.parent.mkdir(parents=True)
        target.write_text("previous", encoding="utf-8")
        service = MarkdownExtractionService()

        report = service.extract_directory(self.source, self.out, [ExtractionMethod.PYPDF])
        self.assertEqual(report.summary()["skipped"], 1)
        self.assertEqual(target.read_text(encoding="utf-8"), "previous")

        report = service.extract_directory(
            self.source, self.out, [ExtractionMethod.PYPDF], overwrite=True
        )
        self.assertEqual(report.summary()["written"], 2)
        self.assertIn("Overpotential", target.read_text(encoding="utf-8"))

    def test_failed_file_is_reported_and_batch_continues(self):
        (self.source / "0_broken.pdf").write_bytes(b"not really a pdf")
        service = MarkdownExtractionService()

        report = service.extract_directory(self.source, self.out, [ExtractionMethod.PYPDF])

        statuses = {o.source: o.status for o in report.outcomes}
        self.assertEqual(statuses["0_broken.pdf"], "failed")
        self.assertEqual(statuses["a_paper.PDF"], "written")
        self.assertEqual(statuses["b_paper.pdf"], "written")
        self.assertFalse((self.out / "pypdf" / "0_broken.md").exists())
        self.assertEqual(list(self.out.rglob("*.tmp")), [])

    def test_unreachable_ocr_server_skips_remaining_ocr_files(self):
        ocr = MagicMock()
        ocr.ocr_document.side_effect = ConnectionError("Connection refused")
        service = MarkdownExtractionService(ocr_service=ocr)

        report = service.extract_directory(self.source, self.out, [ExtractionMethod.OCR])

        self.assertEqual(ocr.ocr_document.call_count, 1)
        self.assertEqual(report.summary()["failed"], 2)
        self.assertIn("Connection refused", present(report.outcomes[1].error))

    def test_a_slow_answer_fails_only_its_own_file(self):
        ocr = fake_ocr_service(["text"])
        answer = ocr.ocr_document.side_effect

        def slow_once(**kwargs):
            if ocr.ocr_document.call_count == 1:
                raise answer_timeout()
            return answer(**kwargs)

        ocr.ocr_document.side_effect = slow_once
        service = MarkdownExtractionService(ocr_service=ocr)

        report = service.extract_directory(self.source, self.out, [ExtractionMethod.OCR])

        self.assertEqual([o.status for o in report.outcomes], ["failed", "written"])

    def test_a_server_that_cannot_be_connected_to_skips_the_other_files(self):
        for error in (connect_timeout(), unreachable()):
            ocr = MagicMock()
            ocr.ocr_document.side_effect = error
            service = MarkdownExtractionService(ocr_service=ocr)
            service.extract_directory(self.source, self.out, [ExtractionMethod.OCR])
            self.assertEqual(ocr.ocr_document.call_count, 1)

    def test_report_json_is_written(self):
        service = MarkdownExtractionService()

        service.extract_directory(self.source, self.out, [ExtractionMethod.PYPDF])

        report = json.loads((self.out / "_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["total"], 2)
        self.assertEqual(len(report["outcomes"]), 2)
        self.assertIsNotNone(report["finished_at"])

    def test_missing_source_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            MarkdownExtractionService().extract_directory(
                self.root / "missing", self.out, [ExtractionMethod.PYPDF]
            )


if __name__ == "__main__":
    unittest.main()
