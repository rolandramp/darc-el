import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import api
from core.extraction import BatchExtractionReport, ExtractionMethod, FileOutcome
from core.property_analysis import Rendition
from fastapi.testclient import TestClient
from service import workspace
from service.chunk_store import IndexRecord, InMemoryChunkStore
from service.corpus_service import CorpusService, DuplicateDocument, UploadRejected
from service.markdown_extraction_service import (
    MarkdownExtractionService,
    load_report,
    merge_reports,
)
from service.rendition_index_service import RenditionIndexService
from service.rendition_store import RenditionStore, fingerprint
from service.workspace import Neo4jStorage

import main
from tests.fakes import markdown
from tests.paths import REPO_ROOT

PDF = b"%PDF-1.7\n%fake\n"
DOI_A = "10.1002/adfm.202107862"
DOI_B = "10.1039/d3mh02090h"


def outcome(source, method, status, error=None):
    return FileOutcome(source=source, method=method, status=status, error=error)


def report(*outcomes):
    return BatchExtractionReport(
        source_dir="s", output_dir="o", started_at="t", outcomes=list(outcomes)
    )


class FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail

    def embed_documents(self, texts):
        if self.fail:
            raise ConnectionError("embed server down")
        return [[1.0, float(len(t))] for t in texts]


class CorpusFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "data"
        self.extracted = Path(temp.name) / "extracted"
        self.source.mkdir()
        (self.source / "10.1002_adfm.202107862.pdf").write_bytes(PDF)
        (self.source / "10.1039_D3MH02090H.pdf").write_bytes(PDF)
        (self.source / "ground_truth").mkdir()  # the Ground Truth folder is no Document
        (self.source / "notes.xlsx").write_bytes(b"not a Document")
        (self.source / "notes.pdf").write_bytes(PDF)  # not named after a DOI
        self.corpus = CorpusService(self.source, self.extracted, ground_truth_dois=[DOI_B])

    def write_rendition(self, stem, rendition, pages=None):
        path = self.extracted / rendition / f"{stem}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown(pages or {1: "Overpotential of 300 mV."}, stem), encoding="utf-8")
        return path

    def documents(self, states=None):
        return {d.doi: d for d in self.corpus.list_documents(states if states is not None else {})}


class MergeReportTest(unittest.TestCase):
    def test_last_outcome_wins_per_file_and_method(self):
        first = report(
            outcome("a.pdf", ExtractionMethod.OCR, "failed", "down"),
            outcome("b.pdf", ExtractionMethod.OCR, "written"),
        )
        second = report(outcome("a.pdf", ExtractionMethod.OCR, "written"))
        merged = merge_reports(first, second)
        by_source = {o.source: o.status for o in merged.outcomes}
        self.assertEqual(by_source, {"a.pdf": "written", "b.pdf": "written"})
        self.assertEqual(merged.total, 2)

    def test_skipped_does_not_hide_an_earlier_outcome(self):
        first = report(outcome("a.pdf", ExtractionMethod.PYPDF, "written"))
        second = report(outcome("a.pdf", ExtractionMethod.PYPDF, "skipped"))
        self.assertEqual(merge_reports(first, second).outcomes[0].status, "written")

    def test_write_report_merges_with_the_file(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            service = MarkdownExtractionService()
            service.write_report(out, report(outcome("a.pdf", ExtractionMethod.OCR, "failed", "x")))
            service.write_report(out, report(outcome("b.pdf", ExtractionMethod.OCR, "written")))
            self.assertEqual(len(load_report(out).outcomes), 2)


class ListDocumentsTest(CorpusFixture):
    def test_only_pdfs_named_after_a_doi_are_documents(self):
        documents = self.documents()
        self.assertEqual(set(documents), {DOI_A, DOI_B})
        self.assertTrue(documents[DOI_B].in_ground_truth)
        self.assertFalse(documents[DOI_A].in_ground_truth)

    def test_extraction_states(self):
        self.write_rendition("10.1002_adfm.202107862", "pypdf")
        MarkdownExtractionService.write_report(
            self.extracted,
            report(
                outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.OCR, "failed", "OCR down"),
                outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.PYPDF, "written"),
            ),
        )
        renditions = self.documents()[DOI_A].renditions
        self.assertEqual(renditions["pypdf"].extraction.state, "exists")
        self.assertIsNotNone(renditions["pypdf"].extraction.written_at)
        self.assertEqual(renditions["ocr"].extraction.state, "failed")
        self.assertEqual(renditions["ocr"].extraction.error, "OCR down")
        self.assertEqual(self.documents()[DOI_B].renditions["ocr"].extraction.state, "missing")

    def test_failed_overwrite_keeps_the_old_file_but_shows_the_error(self):
        self.write_rendition("10.1002_adfm.202107862", "ocr")
        MarkdownExtractionService.write_report(
            self.extracted,
            report(outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.OCR, "failed", "boom")),
        )
        extraction = self.documents()[DOI_A].renditions["ocr"].extraction
        self.assertEqual((extraction.state, extraction.error), ("exists", "boom"))

    def test_indexing_states(self):
        path = self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.write_rendition("10.1002_adfm.202107862", "pypdf")
        states = {
            (DOI_A, Rendition.OCR): IndexRecord(
                status="indexed", chunk_count=3, source_hash=fingerprint(path)
            ),
            (DOI_A, Rendition.PYPDF): IndexRecord(
                status="indexed", chunk_count=3, source_hash="older version"
            ),
            (DOI_B, Rendition.OCR): IndexRecord(status="failed", error="embed down"),
        }
        documents = self.documents(states)
        self.assertEqual(documents[DOI_A].renditions["ocr"].indexing.state, "indexed")
        self.assertEqual(documents[DOI_A].renditions["pypdf"].indexing.state, "stale")
        self.assertEqual(documents[DOI_B].renditions["ocr"].indexing.state, "failed")
        self.assertEqual(documents[DOI_B].renditions["pypdf"].indexing.state, "not_indexed")

    def test_chunks_without_their_rendition_are_stale(self):
        states = {(DOI_A, Rendition.OCR): IndexRecord(status="indexed", chunk_count=2)}
        self.assertEqual(self.documents(states)[DOI_A].renditions["ocr"].indexing.state, "stale")

    def test_indexing_is_unknown_without_the_chunk_store(self):
        documents = {d.doi: d for d in self.corpus.list_documents(None)}
        self.assertEqual(documents[DOI_A].renditions["ocr"].indexing.state, "unknown")


class IndexOutcomeTest(CorpusFixture):
    def setUp(self):
        super().setUp()
        self.path = self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.chunks = InMemoryChunkStore()
        self.renditions = RenditionStore(root=self.extracted)

    def test_indexing_records_the_rendition_fingerprint_and_a_rewrite_makes_it_stale(self):
        RenditionIndexService(self.renditions, FakeEmbedder(), self.chunks).index(
            DOI_A, Rendition.OCR
        )
        self.assertEqual(
            self.documents(self.chunks.index_states())[DOI_A].renditions["ocr"].indexing.state,
            "indexed",
        )
        self.write_rendition("10.1002_adfm.202107862", "ocr", {1: "Rewritten by OCR."})
        self.assertEqual(
            self.documents(self.chunks.index_states())[DOI_A].renditions["ocr"].indexing.state,
            "stale",
        )

    def test_failure_is_recorded(self):
        outcome = RenditionIndexService(
            self.renditions, FakeEmbedder(fail=True), self.chunks
        ).index(DOI_A, Rendition.OCR)
        self.assertEqual(outcome.status, "failed")
        indexing = self.documents(self.chunks.index_states())[DOI_A].renditions["ocr"].indexing
        self.assertEqual(indexing.state, "failed")
        self.assertIn("embed server down", indexing.error)

    def test_delete_document_drops_chunks_and_outcomes(self):
        RenditionIndexService(self.renditions, FakeEmbedder(), self.chunks).index(
            DOI_A, Rendition.OCR
        )
        self.assertGreater(self.chunks.delete_document(DOI_A), 0)
        self.assertEqual(self.chunks.index_states(), {})


class UploadTest(CorpusFixture):
    def test_file_named_after_its_doi_is_stored_as_is(self):
        doi, path = self.corpus.store_upload("10.1016_j.cattod.2006.05.051.pdf", PDF)
        self.assertEqual(doi, "10.1016/j.cattod.2006.05.051")
        self.assertEqual(path.name, "10.1016_j.cattod.2006.05.051.pdf")
        self.assertIn(doi, self.corpus.pdfs())

    def test_doi_field_names_the_file(self):
        doi, path = self.corpus.store_upload(
            "paper-final.pdf", PDF, "https://doi.org/10.1021/ACS.X.1"
        )
        self.assertEqual(doi, "10.1021/acs.x.1")
        self.assertEqual(path.name, "10.1021_acs.x.1.pdf")

    def test_rejections(self):
        cases = [
            ("paper.docx", PDF, None),  # not a PDF by name
            ("10.1000_x.pdf", b"PK\x03\x04", None),  # not a PDF by content
            ("paper-final.pdf", PDF, None),  # no DOI
            ("paper.pdf", PDF, "not a doi"),
            ("paper.pdf", PDF, "10.1000/a/b"),  # a file name can't give this DOI back
        ]
        for file_name, data, doi in cases:
            with self.subTest(file_name=file_name, doi=doi), self.assertRaises(UploadRejected):
                self.corpus.store_upload(file_name, data, doi)
        self.assertEqual(len(list(self.source.glob("*.pdf"))), 3)

    def test_existing_document_is_rejected_whatever_the_case(self):
        with self.assertRaises(DuplicateDocument):
            self.corpus.store_upload("x.pdf", PDF, "10.1039/D3MH02090H")


class DeleteTest(CorpusFixture):
    def test_removes_pdf_renditions_and_report_entries(self):
        self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.write_rendition("10.1002_adfm.202107862", "pypdf")
        MarkdownExtractionService.write_report(
            self.extracted,
            report(
                outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.OCR, "failed", "x"),
                outcome("10.1039_D3MH02090H.pdf", ExtractionMethod.OCR, "written"),
            ),
        )
        result = self.corpus.delete(DOI_A)
        self.assertEqual(sorted(result["renditions_removed"]), ["ocr", "pypdf"])
        self.assertNotIn(DOI_A, self.corpus.pdfs())
        self.assertEqual(list(self.extracted.glob("*/10.1002_adfm.202107862.md")), [])
        self.assertEqual(
            [o.source for o in load_report(self.extracted).outcomes], ["10.1039_D3MH02090H.pdf"]
        )

    def test_unknown_document(self):
        with self.assertRaises(FileNotFoundError):
            self.corpus.delete("10.9999/none")


class DocumentRoutesTest(CorpusFixture):
    def setUp(self):
        super().setUp()
        api.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        self.chunk_store = MagicMock()
        self.chunk_store.index_states.return_value = {}
        self.chunk_store.delete_document.return_value = 4
        self.extractor = MagicMock()
        self.extractor.extract_files.side_effect = lambda pdfs, out, methods, overwrite, cb: (
            report()
        )
        for target in (
            patch.dict(
                "os.environ",
                {
                    "EXTRACTION_SOURCE_ROOT": str(self.source),
                    "EXTRACTION_OUTPUT_ROOT": str(self.extracted),
                    "DOI_OVERRIDES_PATH": str(self.source / "none.yaml"),
                    "GROUND_TRUTH_PATH": str(self.source / "none.xlsx"),
                },
            ),
            patch("main.load_dotenv"),
            patch.object(Neo4jStorage, "chunk_store", return_value=self.chunk_store),
            patch.object(workspace, "MarkdownExtractionService", return_value=self.extractor),
        ):
            target.start()
            self.addCleanup(target.stop)

    def wait_for_extraction(self, client):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = client.get("/extract/status").json()
            if status["state"] in ("completed", "failed"):
                return status
            time.sleep(0.02)
        raise AssertionError(f"extraction never finished: {status}")

    def test_list_documents(self):
        with TestClient(main.app) as client:
            body = client.get("/documents").json()
        self.assertEqual(body["count"], 2)
        self.assertIsNone(body["index_error"])
        self.assertEqual(
            body["documents"][0]["renditions"]["ocr"]["extraction"]["state"], "missing"
        )

    def test_list_documents_when_neo4j_is_down(self):
        self.chunk_store.index_states.side_effect = RuntimeError("no Neo4j")
        with TestClient(main.app) as client:
            body = client.get("/documents").json()
        self.assertIn("no Neo4j", body["index_error"])
        self.assertEqual(body["documents"][0]["renditions"]["ocr"]["indexing"]["state"], "unknown")

    def test_upload_stores_and_starts_extraction_of_the_stored_documents(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/upload",
                files=[
                    ("files", ("paper.pdf", PDF, "application/pdf")),
                ],
                data={"doi": "10.1000/new.1", "extract": ["pypdf"]},
            )
            self.wait_for_extraction(client)
        body = response.json()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["files"][0]["stored_as"], "10.1000_new.1.pdf")
        self.assertEqual(body["extraction"]["status"], "started")
        pdfs, _, methods, overwrite, _ = self.extractor.extract_files.call_args.args
        self.assertEqual([p.name for p in pdfs], ["10.1000_new.1.pdf"])
        self.assertEqual(methods, [ExtractionMethod.PYPDF])
        self.extractor.write_report.assert_called_once()

    def test_upload_reports_rejected_and_duplicate_files(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/upload",
                files=[
                    ("files", ("10.1039_D3MH02090H.pdf", PDF, "application/pdf")),
                    ("files", ("notes.txt", b"hello", "text/plain")),
                ],
                data={"extract": ["pypdf"]},
            )
        body = response.json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual([f["status"] for f in body["files"]], ["duplicate", "rejected"])
        self.assertEqual(body["extraction"], {"status": "not_requested"})

    def test_upload_doi_field_needs_a_single_file(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/upload",
                files=[("files", ("a.pdf", PDF, "application/pdf"))] * 2,
                data={"doi": "10.1000/x"},
            )
        self.assertEqual(response.status_code, 400)

    def test_upload_while_busy_stores_but_does_not_extract(self):
        main.app.state.operations.status("indexing")["state"] = "running"
        with TestClient(main.app) as client:
            response = client.post(
                "/upload",
                files=[("files", ("10.1000_new.2.pdf", PDF, "application/pdf"))],
                data={"extract": ["ocr"]},
            )
        body = response.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["extraction"]["status"], "not_started")
        self.assertIn("Indexing", body["extraction"]["reason"])

    def test_extract_chosen_documents(self):
        with TestClient(main.app) as client:
            response = client.post(
                "/extract/batch", json={"dois": [DOI_B], "methods": ["ocr"], "overwrite": True}
            )
            self.wait_for_extraction(client)
        self.assertEqual(response.status_code, 202, response.text)
        pdfs, out, methods, overwrite, _ = self.extractor.extract_files.call_args.args
        self.assertEqual([p.name for p in pdfs], ["10.1039_D3MH02090H.pdf"])
        self.assertEqual(out, self.extracted.resolve())
        self.assertTrue(overwrite)

    def test_extract_unknown_document_is_rejected(self):
        with TestClient(main.app) as client:
            response = client.post("/extract/batch", json={"dois": ["10.9999/none"]})
        self.assertEqual(response.status_code, 400)
        self.assertIn("10.9999/none", response.json()["detail"])

    def test_read_rendition(self):
        self.write_rendition("10.1039_D3MH02090H", "ocr")
        with TestClient(main.app) as client:
            found = client.get(f"/documents/{DOI_B}/renditions/ocr")
            missing = client.get(f"/documents/{DOI_B}/renditions/pypdf")
        self.assertEqual(found.status_code, 200)
        self.assertIn("## Page 1", found.text)
        self.assertEqual(missing.status_code, 404)

    def test_delete_document(self):
        with TestClient(main.app) as client:
            response = client.delete(f"/documents/{DOI_A}")
            missing = client.delete(f"/documents/{DOI_A}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["chunks_removed"], 4)
        self.chunk_store.delete_document.assert_called_once_with(DOI_A)
        self.assertEqual(missing.status_code, 404)

    def test_delete_is_refused_while_a_job_runs(self):
        main.app.state.operations.status("extraction")["state"] = "running"
        with TestClient(main.app) as client:
            response = client.delete(f"/documents/{DOI_A}")
        self.assertEqual(response.status_code, 409)
        self.assertIn(DOI_A, self.corpus.pdfs())


if __name__ == "__main__":
    unittest.main()
