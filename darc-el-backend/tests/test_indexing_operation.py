"""Indexing's Background Operation, started without HTTP and run with a recording fake."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import indexing
from indexing import InMemoryChunkStore, RenditionIndexRequest
from infra.errors import NotConfigured
from vocabulary import Rendition
from workspace import MemoryStorage, Workspace

import analyze_cli
from tests.fakes import (
    CHUNK_VERSIONS,
    WINDOW_SET,
    FakeModels,
    RecordingOperation,
    cli_workspace,
    markdown,
)
from tests.test_retrieval import PAGES, FakeEmbedder

DOI = "10.1039/d3mh02090h"


class IndexingFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        (root / "ocr" / "plain").mkdir(parents=True)
        (root / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown(PAGES), encoding="utf-8"
        )
        self.chunks = InMemoryChunkStore()
        self.workspace = Workspace(
            source_root=root / "data",
            extracted_root=root,
            ground_truth=None,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None, embedder=FakeEmbedder()),
            storage=MemoryStorage(chunks=self.chunks),
        )

    def launch(self, **request):
        return indexing.start(RenditionIndexRequest(**request))(self.workspace)


class IndexingOperationTest(IndexingFixture):
    def test_setup_describes_the_launch(self):
        launch = self.launch(rendition="ocr", dois=[DOI], overwrite=True)

        self.assertEqual(launch.message, "Indexing started.")
        self.assertEqual(
            launch.fields,
            {
                "rendition": "ocr",
                "dois": [DOI],
                "overwrite": True,
                "chunk_version": "window-1200-150",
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
                "rendition": "ocr",
                "dois": [DOI],
                "overwrite": True,
                "chunk_version": "window-1200-150",
            },
        )

    def test_work_reports_each_document_and_stores_its_chunks(self):
        operation = RecordingOperation()
        result = self.launch(rendition="ocr", dois=[DOI, "10.1000/missing"]).work(operation)

        self.assertEqual(
            [(i["done"], i["total"], i["current"]) for i in operation.progress_items],
            [(1, 2, DOI), (2, 2, "10.1000/missing")],
        )
        first, second = (i["outcome"] for i in operation.progress_items)
        self.assertEqual((first["status"], first["chunk_count"]), ("indexed", 3))
        self.assertEqual(first["rendition"], "ocr")
        self.assertEqual(second["status"], "failed")
        self.assertEqual(operation.fields, {"done": 2, "total": 2, "current": "10.1000/missing"})
        self.assertEqual(result["summary"], {"indexed": 1, "skipped": 0, "failed": 1})
        self.assertEqual(result["message"], "ocr: 1 indexed, 0 skipped, 1 failed.")
        self.assertNotIn("state", result)
        self.assertEqual(self.chunks.count(DOI, Rendition.OCR, WINDOW_SET), 3)

    def test_indexed_documents_are_skipped_unless_overwrite(self):
        self.launch().work(RecordingOperation())

        again = self.launch().work(RecordingOperation())
        overwritten = self.launch(overwrite=True).work(RecordingOperation())

        self.assertEqual(again["summary"], {"indexed": 0, "skipped": 1, "failed": 0})
        self.assertEqual(overwritten["summary"], {"indexed": 1, "skipped": 0, "failed": 0})

    def test_without_an_embedding_model_it_is_refused_before_anything_runs(self):
        self.workspace = self.workspace.replace(models=FakeModels(client=None))

        with self.assertRaisesRegex(NotConfigured, "No embedding model configured"):
            self.launch()
        self.assertEqual(self.chunks.chunks, {})


class IndexCliTest(IndexingFixture):
    """`analyze index` runs the same operation and prints a line per Document and a summary."""

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            cli_workspace(models=self.workspace.models, storage=self.workspace.storage),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = analyze_cli.main(["index", "--extracted-root", str(self.root), *args])
        return code, stdout.getvalue().splitlines(), stderr.getvalue()

    def test_prints_a_line_per_document_and_a_summary(self):
        code, lines, _ = self.run_cli()

        self.assertEqual(code, 0)
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], rf"^\[1/1\] indexed {re.escape(DOI)} 3 chunks( \(\d+\.\ds\))?$")
        self.assertEqual(lines[1], "Done: 1 indexed or skipped, 0 failed.")

    def test_a_skipped_document_has_no_duration(self):
        self.run_cli()
        code, lines, _ = self.run_cli()

        self.assertEqual(code, 0)
        self.assertEqual(
            lines, [f"[1/1] skipped {DOI} 3 chunks", "Done: 1 indexed or skipped, 0 failed."]
        )

    def test_a_failure_is_printed_with_its_error_and_exits_1(self):
        code, lines, _ = self.run_cli("--dois", "10.1000/missing")

        self.assertEqual(code, 1)
        self.assertRegex(
            lines[0], r"^\[1/1\] failed  10\.1000/missing 0 chunks  .*no ocr Rendition"
        )
        self.assertEqual(lines[1], "Done: 0 indexed or skipped, 1 failed.")

    def test_without_an_embedding_model_it_exits_2(self):
        self.workspace = self.workspace.replace(models=FakeModels(client=None))

        code, lines, err = self.run_cli()

        self.assertEqual((code, lines), (2, []))
        self.assertIn("No embedding model configured", err)


if __name__ == "__main__":
    unittest.main()
