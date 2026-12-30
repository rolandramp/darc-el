import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote, unquote

import workspace
from corpus import (
    CorpusService,
    DuplicateDocument,
    RenditionStore,
    SourceText,
    UploadRejected,
    body_hash,
    fingerprint,
    rendition_file,
    with_frontmatter,
)
from fastapi.responses import FileResponse
from fastapi.testclient import TestClient
from ground_truth import InMemoryGroundTruthStore
from indexing import (
    ChunkSet,
    IndexRecord,
    InMemoryChunkStore,
    RenditionChunk,
    RenditionIndexService,
)
from pypdf import PdfWriter
from text_extraction import (
    BatchExtractionReport,
    ExtractionMethod,
    FileOutcome,
    MarkdownExtractionService,
    TextExtractionOutcomes,
    load_report,
    merge_reports,
)
from vocabulary import Rendition
from workspace import Neo4jStorage

import analyze_cli
import main
from tests.fakes import (
    WINDOW,
    WINDOW_SET,
    FixedChunkRecords,
    InMemoryTextExtractionOutcomes,
    cli_workspace,
    markdown,
)
from tests.paths import REPO_ROOT
from tests.typed import present

PDF = b"%PDF-1.7\n%fake\n"
DOI_A = "10.1002/adfm.202107862"
DOI_B = "10.1039/d3mh02090h"
OTHER_SET = ChunkSet(
    version=WINDOW.model_copy(update={"name": "larger", "size": 2000}),
    embedding_model="fake-embed",
)


def outcome(source, method, status, error=None):
    return FileOutcome(source=source, method=method, status=status, error=error)


def report(*outcomes):
    return BatchExtractionReport(
        source_dir="s", output_dir="o", started_at="t", outcomes=list(outcomes)
    )


class FakeEmbedder:
    model_name = "fake-embed"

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
        self.corpus = self.corpus_with(FixedChunkRecords({}))

    def corpus_with(self, chunks, outcomes=None):
        return CorpusService(
            self.source,
            self.extracted,
            ground_truth_dois=lambda: {DOI_B},
            outcomes=outcomes if outcomes is not None else TextExtractionOutcomes(self.extracted),
            chunk_records=lambda: chunks,
            default_chunk_set_id=lambda: WINDOW_SET.id,
        )

    def write_rendition(self, stem, rendition, pages=None):
        path = rendition_file(self.extracted, Rendition(rendition), stem)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown(pages or {1: "Overpotential of 300 mV."}, stem), encoding="utf-8")
        return path

    def documents(self, states=None):
        listing = self.corpus_with(FixedChunkRecords(states or {})).list_documents()
        return {d.doi: d for d in listing.documents}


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
            self.assertEqual(len(present(load_report(out)).outcomes), 2)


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
            (DOI_A, Rendition.OCR, WINDOW_SET.id): IndexRecord(
                status="indexed", chunk_count=3, source_hash=fingerprint(path)
            ),
            (DOI_A, Rendition.PYPDF, WINDOW_SET.id): IndexRecord(
                status="indexed", chunk_count=3, source_hash="older version"
            ),
            (DOI_B, Rendition.OCR, WINDOW_SET.id): IndexRecord(status="failed", error="embed down"),
        }
        documents = self.documents(states)
        self.assertEqual(documents[DOI_A].renditions["ocr"].indexing.state, "indexed")
        self.assertEqual(documents[DOI_A].renditions["pypdf"].indexing.state, "stale")
        self.assertEqual(documents[DOI_B].renditions["ocr"].indexing.state, "failed")
        self.assertEqual(documents[DOI_B].renditions["pypdf"].indexing.state, "not_indexed")

    def test_each_chunk_set_has_its_own_state(self):
        path = self.write_rendition("10.1002_adfm.202107862", "ocr")
        states = {
            (DOI_A, Rendition.OCR, WINDOW_SET.id): IndexRecord(
                status="indexed", chunk_count=3, source_hash=fingerprint(path)
            ),
            (DOI_A, Rendition.OCR, OTHER_SET.id): IndexRecord(
                status="indexed",
                chunk_count=2,
                source_hash="older version",
                chunk_version="larger",
                chunk_values={"size": 2000},
                embedding_model="fake-embed",
            ),
        }
        documents = self.documents(states)
        ocr = documents[DOI_A].renditions["ocr"]
        self.assertEqual((ocr.indexing.state, ocr.indexing.chunk_count), ("indexed", 3))
        self.assertEqual(
            [other.model_dump(exclude={"indexed_at", "error"}) for other in ocr.other_chunk_sets],
            [
                {
                    "chunk_set": OTHER_SET.id,
                    "chunk_version": "larger",
                    "chunk_values": {"size": 2000},
                    "embedding_model": "fake-embed",
                    "state": "stale",
                    "chunk_count": 2,
                }
            ],
        )
        self.assertEqual(documents[DOI_A].renditions["pypdf"].other_chunk_sets, [])
        self.assertEqual(documents[DOI_B].renditions["ocr"].other_chunk_sets, [])

    def test_each_rendition_is_opened_at_most_once(self):
        # On a bind mount every open costs milliseconds, and there are hundreds of Renditions.
        stem = "10.1002_adfm.202107862"
        paths = {r: self.write_rendition(stem, r) for r in ("pypdf", "ocr", "ocr_figures")}
        figures = paths["ocr_figures"]
        ocr_text = body_hash(paths["ocr"].read_text(encoding="utf-8"))
        figures.write_text(
            with_frontmatter(figures.read_text(encoding="utf-8"), ocr_text=ocr_text),
            encoding="utf-8",
        )
        states = {
            (DOI_A, Rendition(name), chunk_set.id): IndexRecord(
                status="indexed", chunk_count=3, source_hash=fingerprint(path)
            )
            for name, path in paths.items()
            for chunk_set in (WINDOW_SET, OTHER_SET)
        }
        opened = []
        real_open = io.open

        def counting_open(file, *args, **kwargs):
            opened.append(Path(file))
            return real_open(file, *args, **kwargs)

        with patch("io.open", counting_open):
            renditions = self.documents(states)[DOI_A].renditions

        self.assertEqual(
            {name: opened.count(path) for name, path in paths.items()},
            {"pypdf": 1, "ocr": 1, "ocr_figures": 1},
        )
        self.assertEqual({r.indexing.state for r in renditions.values()}, {"indexed"})
        self.assertIs(renditions["ocr_figures"].extraction.from_earlier_ocr, False)

    def test_chunks_without_their_rendition_are_stale(self):
        states = {
            (DOI_A, Rendition.OCR, WINDOW_SET.id): IndexRecord(status="indexed", chunk_count=2)
        }
        self.assertEqual(self.documents(states)[DOI_A].renditions["ocr"].indexing.state, "stale")

    def test_indexing_is_unknown_when_the_chunk_store_cannot_be_reached(self):
        listing = self.corpus_with(FixedChunkRecords(RuntimeError("no Neo4j"))).list_documents()
        self.assertEqual(listing.index_error, "no Neo4j")
        self.assertEqual(len(listing.documents), 2)
        for document in listing.documents:
            for status in document.renditions.values():
                self.assertEqual(status.indexing.state, "unknown")

    def test_indexing_is_unknown_when_the_chunk_store_cannot_be_set_up(self):
        def unreachable():
            raise RuntimeError("Neo4j password missing")

        corpus = CorpusService(
            self.source,
            self.extracted,
            ground_truth_dois=set,
            outcomes=InMemoryTextExtractionOutcomes(),
            chunk_records=unreachable,
            default_chunk_set_id=lambda: WINDOW_SET.id,
        )
        listing = corpus.list_documents()
        self.assertEqual(listing.index_error, "Neo4j password missing")
        self.assertEqual(listing.documents[0].renditions["pypdf"].indexing.state, "unknown")


class OcrFiguresTest(CorpusFixture):
    STEM = "10.1002_adfm.202107862"

    def write_figures(self, **frontmatter):
        path = self.write_rendition(self.STEM, "ocr_figures")
        text = with_frontmatter(path.read_text(encoding="utf-8"), **frontmatter)
        path.write_text(text, encoding="utf-8")

    def extraction(self, rendition="ocr_figures"):
        return self.documents()[DOI_A].renditions[rendition].extraction

    def test_figures_are_told_for_ocr_figures_only(self):
        counts = {"figures_read": 3, "figure_values": 8, "figures_failed": ["2:1"]}
        self.write_figures(**counts)
        ocr = self.write_rendition(self.STEM, "ocr")
        ocr.write_text(
            with_frontmatter(ocr.read_text(encoding="utf-8"), **counts), encoding="utf-8"
        )
        figures = self.extraction().figures
        self.assertEqual((figures.read, figures.values, figures.failed), (3, 8, ["2:1"]))
        self.assertIsNone(self.extraction("ocr").figures)

    def test_from_an_earlier_ocr_once_the_ocr_text_is_another(self):
        ocr = self.write_rendition(self.STEM, "ocr")
        self.write_figures(ocr_text=body_hash(ocr.read_text(encoding="utf-8")))
        self.assertIs(self.extraction().from_earlier_ocr, False)

        # Repeated with the same result: only the frontmatter is another.
        ocr.write_text(
            with_frontmatter(ocr.read_text(encoding="utf-8"), extracted_at="later"),
            encoding="utf-8",
        )
        self.assertIs(self.extraction().from_earlier_ocr, False)

        self.write_rendition(self.STEM, "ocr", {1: "Another OCR."})
        self.assertIs(self.extraction().from_earlier_ocr, True)
        self.assertIsNone(self.extraction("ocr").from_earlier_ocr)
        self.assertIsNone(self.extraction("pypdf").from_earlier_ocr)

    def test_from_an_earlier_ocr_is_unknown_without_either_text_or_the_hash(self):
        ocr = self.write_rendition(self.STEM, "ocr")
        self.assertIsNone(self.extraction().from_earlier_ocr)  # no ocr_figures file
        self.write_figures()
        self.assertIsNone(self.extraction().from_earlier_ocr)  # no ocr_text
        self.write_figures(ocr_text="ab12")
        self.assertIs(self.extraction().from_earlier_ocr, True)
        ocr.unlink()
        self.assertIsNone(self.extraction().from_earlier_ocr)  # no ocr file


class PossiblyIncompleteTest(CorpusFixture):
    def flags(self):
        return {doi: d.possibly_incomplete for doi, d in self.documents().items()}

    def store_pdf(self, pages):
        """Upload DOI_A as a real PDF with this many pages."""
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=100, height=100)
        buffer = io.BytesIO()
        writer.write(buffer)
        _, path = self.corpus.store_upload("10.1002_adfm.202107862.pdf", buffer.getvalue())
        return path

    def extract(self, pdf):
        MarkdownExtractionService().extract_files([pdf], self.extracted, [ExtractionMethod.PYPDF])

    def test_a_one_page_pdf_is_flagged_until_it_is_replaced_and_extracted(self):
        self.corpus.delete(DOI_A)
        self.extract(self.store_pdf(pages=1))
        self.assertIs(self.flags()[DOI_A], True)

        self.corpus.delete(DOI_A)
        full = self.store_pdf(pages=2)
        self.assertIsNone(self.flags()[DOI_A])
        self.extract(full)
        self.assertIs(self.flags()[DOI_A], False)

    def test_unknown_without_a_page_count(self):
        # One page of text, but the frontmatter doesn't say how many the PDF has.
        self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.assertEqual(self.flags(), {DOI_A: None, DOI_B: None})

    def test_a_rendition_of_the_full_pdf_outweighs_one_left_from_the_one_page_pdf(self):
        for rendition, count in (("pypdf", 12), ("ocr", 1)):
            path = self.write_rendition("10.1002_adfm.202107862", rendition)
            text = path.read_text(encoding="utf-8")
            path.write_text(
                text.replace("---\n", f"---\npage_count: {count}\n", 1), encoding="utf-8"
            )
        self.assertIs(self.flags()[DOI_A], False)

    def test_a_page_count_in_the_text_is_not_the_pdfs(self):
        self.write_rendition("10.1002_adfm.202107862", "ocr", {1: "page_count: 1"})
        self.assertIsNone(self.flags()[DOI_A])


class IndexOutcomeTest(CorpusFixture):
    def setUp(self):
        super().setUp()
        self.path = self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.chunks = InMemoryChunkStore()
        self.renditions = RenditionStore(root=self.extracted)

    def test_indexing_records_the_rendition_fingerprint_and_a_rewrite_makes_it_stale(self):
        RenditionIndexService(self.renditions, FakeEmbedder(), self.chunks, WINDOW).index(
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

    def test_a_changed_ocr_text_makes_only_its_own_chunks_stale(self):
        stem = "10.1002_adfm.202107862"
        self.write_rendition(stem, "ocr_figures")
        index = RenditionIndexService(self.renditions, FakeEmbedder(), self.chunks, WINDOW).index

        def states():
            renditions = self.documents(self.chunks.index_states())[DOI_A].renditions
            return {name: status.indexing.state for name, status in renditions.items()}

        for changed, other in (("ocr", "ocr_figures"), ("ocr_figures", "ocr")):
            with self.subTest(changed=changed):
                for rendition in (Rendition.OCR, Rendition.OCR_FIGURES):
                    index(DOI_A, rendition, overwrite=True)
                self.assertEqual(
                    states(), {"pypdf": "not_indexed", "ocr": "indexed", "ocr_figures": "indexed"}
                )
                self.write_rendition(stem, changed, {1: f"{changed} was rewritten."})
                self.assertEqual(
                    states(), {"pypdf": "not_indexed", changed: "stale", other: "indexed"}
                )

    def test_failure_is_recorded(self):
        outcome = RenditionIndexService(
            self.renditions, FakeEmbedder(fail=True), self.chunks, WINDOW
        ).index(DOI_A, Rendition.OCR)
        self.assertEqual(outcome.status, "failed")
        indexing = self.documents(self.chunks.index_states())[DOI_A].renditions["ocr"].indexing
        self.assertEqual(indexing.state, "failed")
        self.assertIn("embed server down", indexing.error)

    def test_delete_document_drops_chunks_and_outcomes(self):
        RenditionIndexService(self.renditions, FakeEmbedder(), self.chunks, WINDOW).index(
            DOI_A, Rendition.OCR
        )
        self.assertGreater(self.chunks.delete_document(DOI_A), 0)
        self.assertEqual(self.chunks.index_states(), {})


class UploadTest(CorpusFixture):
    def test_file_named_after_its_doi_is_stored_as_is(self):
        doi, path = self.corpus.store_upload("10.1016_j.cattod.2006.05.051.pdf", PDF)
        self.assertEqual(doi, "10.1016/j.cattod.2006.05.051")
        self.assertEqual(path.name, "10.1016_j.cattod.2006.05.051.pdf")
        self.assertEqual(path.read_bytes(), PDF)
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
    def setUp(self):
        super().setUp()
        self.chunks = InMemoryChunkStore()
        for doi, rendition, count in (
            (DOI_A, Rendition.OCR, 2),
            (DOI_A, Rendition.PYPDF, 1),
            (DOI_B, Rendition.OCR, 3),
        ):
            chunks = [
                RenditionChunk(
                    doi=doi, rendition=rendition, index=i, page=1, text="t", embedding=[1.0]
                )
                for i in range(count)
            ]
            self.chunks.replace(doi, "f.pdf", rendition, WINDOW_SET, chunks, SourceText())
            self.chunks.record_index(
                doi, "f.pdf", rendition, WINDOW_SET, "indexed", chunk_count=count
            )
        self.outcomes = InMemoryTextExtractionOutcomes(
            outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.OCR, "failed", "x"),
            outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.PYPDF, "written"),
            outcome("10.1039_D3MH02090H.pdf", ExtractionMethod.OCR, "written"),
        )
        self.corpus = self.corpus_with(self.chunks, self.outcomes)

    def test_removes_pdf_renditions_outcomes_and_chunks(self):
        self.write_rendition("10.1002_adfm.202107862", "ocr")
        self.write_rendition("10.1002_adfm.202107862", "ocr_figures")
        self.write_rendition("10.1002_adfm.202107862", "pypdf")
        result = self.corpus.delete(DOI_A)
        self.assertEqual(
            result,
            {
                "doi": DOI_A,
                "file_name": "10.1002_adfm.202107862.pdf",
                "renditions_removed": ["pypdf", "ocr", "ocr_figures"],
                "chunks_removed": 3,
                "chunk_error": None,
            },
        )
        self.assertNotIn(DOI_A, self.corpus.pdfs())
        self.assertEqual(list(self.extracted.rglob("10.1002_adfm.202107862.md")), [])
        self.assertEqual(list(self.outcomes.last()), [("10.1039_D3MH02090H.pdf", "ocr")])
        self.assertEqual(set(self.chunks.index_states()), {(DOI_B, Rendition.OCR, WINDOW_SET.id)})

    def test_forgets_outcomes_in_the_text_extraction_outcomes_file(self):
        MarkdownExtractionService.write_report(
            self.extracted,
            report(
                outcome("10.1002_adfm.202107862.pdf", ExtractionMethod.OCR, "failed", "x"),
                outcome("10.1039_D3MH02090H.pdf", ExtractionMethod.OCR, "written"),
            ),
        )
        self.corpus_with(self.chunks).delete(DOI_A)
        self.assertEqual(
            [o.source for o in present(load_report(self.extracted)).outcomes],
            ["10.1039_D3MH02090H.pdf"],
        )

    def test_a_chunk_store_error_is_reported_and_the_files_still_go(self):
        result = self.corpus_with(
            FixedChunkRecords(RuntimeError("no Neo4j")), self.outcomes
        ).delete(DOI_A)
        self.assertEqual((result["chunks_removed"], result["chunk_error"]), (0, "no Neo4j"))
        self.assertNotIn(DOI_A, self.corpus.pdfs())
        self.assertNotIn(("10.1002_adfm.202107862.pdf", "ocr"), self.outcomes.last())

    def test_unknown_document(self):
        with self.assertRaises(FileNotFoundError):
            self.corpus.delete("10.9999/none")
        self.assertEqual(len(self.chunks.index_states()), 3)


class DocumentsCommandTest(CorpusFixture):
    def test_a_separate_column_per_rendition(self):
        self.write_rendition("10.1002_adfm.202107862", "ocr_figures")
        self.write_rendition("10.1039_D3MH02090H", "pypdf")
        printed = io.StringIO()
        with (
            cli_workspace(ground_truth=None),
            contextlib.redirect_stdout(printed),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = analyze_cli.main(["documents", "--extracted-root", str(self.extracted)])
        self.assertEqual(code, 0)
        header, *rows = printed.getvalue().splitlines()
        self.assertEqual(header.split(), ["doi", "pypdf", "ocr", "ocr_figures"])
        starts = [header.index(f" {name} ") + 1 for name in ("pypdf", "ocr", "ocr_figures")]
        cells = {row.split()[0]: [row[at:].split()[0] for at in starts] for row in rows}
        self.assertEqual(cells, {DOI_A: ["-", "-", "yes"], DOI_B: ["yes", "-", "-"]})


class DocumentRoutesTest(CorpusFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        self.chunk_store = MagicMock()
        self.chunk_store.index_states.return_value = {}
        self.chunk_store.delete_document.return_value = 4
        self.extractor = MagicMock()
        self.extractor.extract_files.side_effect = lambda pdfs, out, methods, overwrite, cb, **_: (
            report()
        )
        for target in (
            patch.dict(
                "os.environ",
                {
                    "EXTRACTION_SOURCE_ROOT": str(self.source),
                    "EXTRACTION_OUTPUT_ROOT": str(self.extracted),
                    "DOI_OVERRIDES_PATH": str(self.source / "none.yaml"),
                    "CHUNKING_PATH": str(REPO_ROOT / "config" / "chunking.yaml"),
                },
            ),
            patch("main.load_dotenv"),
            patch.object(Neo4jStorage, "chunk_store", return_value=self.chunk_store),
            patch.object(
                Neo4jStorage, "ground_truth_store", side_effect=lambda: InMemoryGroundTruthStore()
            ),
            patch.object(workspace, "MarkdownExtractionService", side_effect=self.build_extractor),
        ):
            target.start()
            self.addCleanup(target.stop)

    def build_extractor(self, ocr_service):
        """The fake extractor keeps the OCR service it is built with, as the real one does."""
        self.extractor.ocr_service = ocr_service
        return self.extractor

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
        for document in body["documents"]:
            self.assertEqual(list(document["renditions"]), ["pypdf", "ocr", "ocr_figures"])
            for status in document["renditions"].values():
                self.assertEqual(status["extraction"]["state"], "missing")
                self.assertEqual(status["indexing"]["state"], "not_indexed")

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
        self.write_rendition("10.1039_D3MH02090H", "ocr_figures", {1: "With figures."})
        with TestClient(main.app) as client:
            figures = client.get(f"/documents/{DOI_B}/renditions/ocr_figures")
            found = client.get(f"/documents/{DOI_B}/renditions/ocr")
            missing = client.get(f"/documents/{DOI_B}/renditions/pypdf")
        self.assertEqual(found.status_code, 200)
        self.assertIn("## Page 1", found.text)
        self.assertNotIn("With figures.", found.text)
        self.assertEqual(figures.status_code, 200)
        self.assertIn("With figures.", figures.text)
        self.assertEqual(missing.status_code, 404)

    def test_read_pdf(self):
        content = PDF + bytes(range(256))
        (self.source / "10.1039_D3MH02090H.pdf").write_bytes(content)
        with TestClient(main.app) as client:
            response = client.get(f"/documents/{DOI_B}/pdf")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.content, content)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(
            response.headers["content-disposition"], 'inline; filename="10.1039_D3MH02090H.pdf"'
        )

    def test_read_pdf_finds_the_file_whatever_the_doi_looks_like(self):
        files = {
            "10.21203_rs.3.rs-9014110_v1.pdf": "10.21203/rs.3.rs-9014110/v1",  # an override
            "10.1016_S0920-5861(03)00130-5.pdf": "10.1016/s0920-5861(03)00130-5",
        }
        overrides = str(REPO_ROOT / "config" / "doi_overrides.yaml")
        with (
            patch.dict("os.environ", {"DOI_OVERRIDES_PATH": overrides}),
            TestClient(main.app) as client,
        ):
            for name, doi in files.items():
                (self.source / name).write_bytes(PDF + name.encode())
                for path in (doi, quote(doi, safe=""), f"https://doi.org/{doi.upper()}"):
                    with self.subTest(path):
                        response = client.get(f"/documents/{path}/pdf")
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.content, PDF + name.encode())
                        disposition = response.headers["content-disposition"]
                        self.assertTrue(disposition.startswith("inline; "), disposition)
                        self.assertIn(name, unquote(disposition))

    def test_read_pdf_of_text_that_is_no_doi_is_400(self):
        with TestClient(main.app) as client:
            for text in ("notes", "10.1039", "..%2Fdata%2Fnotes", "10.1039/..%2Fnotes"):
                with self.subTest(text):
                    response = client.get(f"/documents/{text}/pdf")
                    self.assertEqual(response.status_code, 400, response.text)

    def test_read_pdf_of_an_unknown_doi_is_404(self):
        with TestClient(main.app, raise_server_exceptions=False) as client:
            response = client.get("/documents/10.9999/none/pdf")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("10.9999/none", response.json()["detail"])

    def test_read_pdf_is_asked_for_again_after_the_document_was_replaced(self):
        with TestClient(main.app) as client:
            response = client.get(f"/documents/{DOI_B}/pdf")
        self.assertEqual(response.headers.get("cache-control"), "no-cache")

    def read_pdf_changed_before_it_is_sent(self, change):
        """The answer when `change(path)` happens after the route returned, before the file is read."""
        send_file = FileResponse.__call__

        async def change_then_send(response, *args):
            change(Path(response.path))
            await send_file(response, *args)

        with (
            patch.object(FileResponse, "__call__", change_then_send),
            TestClient(main.app, raise_server_exceptions=False) as client,
        ):
            return client.get(f"/documents/{DOI_B}/pdf")

    def test_read_pdf_deleted_before_it_is_sent_is_404(self):
        response = self.read_pdf_changed_before_it_is_sent(Path.unlink)
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("10.1039_D3MH02090H.pdf", response.json()["detail"])

    def test_read_pdf_that_fails_for_another_reason_is_not_called_deleted(self):
        def become_a_folder(path):
            path.unlink()
            path.mkdir()

        response = self.read_pdf_changed_before_it_is_sent(become_a_folder)
        self.assertEqual(response.status_code, 500, response.text)

    def test_read_pdf_replaced_before_it_is_sent_is_the_new_one_in_full(self):
        content = PDF * 3
        response = self.read_pdf_changed_before_it_is_sent(lambda path: path.write_bytes(content))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.content, content)
        self.assertEqual(response.headers["content-length"], str(len(content)))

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
