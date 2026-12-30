"""The `ocr_figures` Rendition: made by Text Extraction, and by "Read figures"."""

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import text_extraction
from corpus import RenditionStore, body_hash, without_figure_blocks
from fastapi.testclient import TestClient
from indexing import RenditionIndexService
from text_extraction import (
    BatchExtractionRequest,
    FigureReadingRequest,
    OcrService,
    TextExtractionOutcomes,
)
from text_extraction.ocr_prompts import (
    CHART_PARSING_PROMPT,
    DOCUMENT_MARKDOWN_PROMPT,
    PLAIN_OCR_PROMPT,
)
from vocabulary import Rendition
from workspace import MemoryStorage, Workspace

import extract_cli
import main
from tests.fakes import (
    CHUNK_VERSIONS,
    OCR_PARAMETERS,
    WINDOW,
    FakeChatClient,
    FakeModels,
    RecordingOperation,
    answer_timeout,
    recording_traces,
    unreachable,
)
from tests.paths import REPO_ROOT
from tests.test_markdown_extraction_service import build_pdf
from tests.test_retrieval import FakeEmbedder

DOI_A, DOI_B = "10.1002/adfm.202107862", "10.1039/d3mh02090h"
PAGE = (
    "Intro.\n\n"
    '<img src="images/bbox_100_100_500_400.jpg" />\n\n'
    '<img src="images/bbox_500_100_900_400.jpg" />\n\n'
    "Fig. 1 Overpotentials."
)
CHART = {"title": "Overpotential", "values": {"Pt": "31", "Ir": "45"}}
BLOCK = "<figure-values>\nChart title: Overpotential\n- Pt: 31\n- Ir: 45\n</figure-values>"
OLD = f'---\nsource: "x.pdf"\nmethod: "ocr"\n---\n\n# x\n\n## Page 1\n\n{PAGE}\n'


class FigureFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source, self.extracted = root / "data", root / "extracted"
        self.source.mkdir()
        self.ocr_dir = self.extracted / "ocr" / "plain"
        self.figures_dir = self.extracted / "ocr" / "figures"
        for stem in ("10.1002_adfm.202107862", "10.1039_D3MH02090H"):
            (self.source / f"{stem}.pdf").write_bytes(build_pdf(["Pt 31"]))
        self.plain_answers = []  # one per figure, then the default
        self.client = FakeChatClient(self.answer)
        ocr = OcrService(client=self.client, model_name="ocr-a", **OCR_PARAMETERS)
        self.workspace = Workspace(
            source_root=self.source,
            extracted_root=self.extracted,
            ground_truth=None,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None, ocr=ocr),
            storage=MemoryStorage(),
        )

    def answer(self, messages, _):
        prompt = messages[0]["content"][1]["text"]
        if prompt == DOCUMENT_MARKDOWN_PROMPT:
            return PAGE
        if prompt == PLAIN_OCR_PROMPT:
            return self.plain_answers.pop(0) if self.plain_answers else "Pt Ir\n31\n45"
        assert prompt == CHART_PARSING_PROMPT
        return json.dumps(CHART)

    def write_old(self, *stems):
        self.ocr_dir.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (self.ocr_dir / f"{stem}.md").write_bytes(OLD.encode())

    def ocr_text(self, stem="10.1039_D3MH02090H"):
        return (self.ocr_dir / f"{stem}.md").read_bytes().decode()

    def text(self, stem="10.1039_D3MH02090H"):
        """The text with figures."""
        return (self.figures_dir / f"{stem}.md").read_bytes().decode()

    def assert_no_figures_file(self, stem="10.1039_D3MH02090H"):
        """Nor a part of one."""
        self.assertEqual(list(self.figures_dir.glob(f"{stem}*")), [])

    def prompts(self):
        """The kinds of calls made since the last time, in order."""
        names = {
            DOCUMENT_MARKDOWN_PROMPT: "page",
            PLAIN_OCR_PROMPT: "plain",
            CHART_PARSING_PROMPT: "chart",
        }
        calls = [names[c["messages"][0]["content"][1]["text"]] for c in self.client.calls]
        self.client.calls.clear()
        return calls

    def extraction_status(self):
        documents = {d.doi: d for d in self.workspace.corpus().list_documents().documents}
        return documents[DOI_B].renditions["ocr_figures"].extraction

    def read(self, operation=None, **request):
        launch = text_extraction.start_figures(FigureReadingRequest(**request))(self.workspace)
        return launch.work(operation or RecordingOperation())


FIGURE_CALLS = ["plain", "chart"] * 2


class NewTextExtractionTest(FigureFixture):
    def extract(self, *methods, **request: Any):
        """(the launch, [(method, status)], the outcomes)"""
        request = {"dois": [DOI_B], **request}
        payload = BatchExtractionRequest(methods=methods, **request)
        launch = text_extraction.start(payload)(self.workspace)
        operation = RecordingOperation()
        launch.work(operation)
        outcomes = [item["outcome"] for item in operation.progress_items]
        self.assertEqual({item["total"] for item in operation.progress_items}, {len(outcomes)})
        return launch, [(o["method"], o["status"]) for o in outcomes], outcomes

    def test_ocr_reads_no_figures(self):
        _, done, outcomes = self.extract("ocr")

        self.assertEqual(done, [("ocr", "written")])
        self.assertEqual(self.prompts(), ["page"])
        self.assertNotIn("figure", self.ocr_text())
        self.assertIsNone(outcomes[0]["figures"])
        self.assert_no_figures_file()

    def test_without_an_ocr_text_both_are_written_and_reported(self):
        launch, done, outcomes = self.extract("ocr_figures")

        self.assertEqual(done, [("ocr", "written"), ("ocr_figures", "written")])
        self.assertEqual(self.prompts(), ["page", *FIGURE_CALLS])
        self.assertEqual(outcomes[1]["figures"], {"read": 2, "values": 4, "failed": 0})
        self.assertEqual(launch.fields["ocr"]["model"], "ocr-a")
        self.assertEqual(
            set(TextExtractionOutcomes(self.extracted).last()),
            {("10.1039_D3MH02090H.pdf", "ocr"), ("10.1039_D3MH02090H.pdf", "ocr_figures")},
        )
        text = self.text().replace("\r\n", "\n")
        self.assertIn(f'bbox_100_100_500_400.jpg" />\n\n{BLOCK}\n\n<img', text)
        self.assertIn('\nmethod: "ocr_figures"\n', text)
        self.assertNotIn('method: "ocr"\n', text)
        self.assertIn(f'\nocr_text: "{body_hash(self.ocr_text())}"\n', text)
        self.assertIn("\ntext_version: 2\nfigures_read: 2\nfigure_values: 4\n", text)
        document = RenditionStore(root=self.extracted).read(DOI_B, Rendition.OCR_FIGURES)
        self.assertTrue(document.source_text.figure_values)
        self.assertIs(self.extraction_status().from_earlier_ocr, False)

    def test_an_existing_ocr_text_is_used_without_ocr(self):
        self.write_old("10.1039_D3MH02090H")
        _, done, _ = self.extract("ocr_figures")

        self.assertEqual(done, [("ocr_figures", "written")])
        self.assertEqual(self.prompts(), FIGURE_CALLS)
        self.assertEqual(self.ocr_text(), OLD)

    def test_an_existing_file_needs_neither_ocr_nor_figures(self):
        self.extract("ocr_figures")
        (self.ocr_dir / "10.1039_D3MH02090H.md").unlink()
        self.prompts()

        _, done, _ = self.extract("ocr_figures")
        self.assertEqual((done, self.prompts()), ([("ocr_figures", "skipped")], []))

    def test_methods_run_in_order_and_only_missing_ocr_texts_are_added(self):
        self.write_old("10.1002_adfm.202107862")
        _, done, outcomes = self.extract("ocr_figures", "pypdf", dois=None)
        self.assertEqual(
            [(o["method"], o["source"][:7]) for o in outcomes],
            [
                ("pypdf", "10.1002"),
                ("pypdf", "10.1039"),
                ("ocr", "10.1039"),
                ("ocr_figures", "10.1002"),
                ("ocr_figures", "10.1039"),
            ],
        )
        self.assertEqual({status for _, status in done}, {"written"})

    def test_when_the_ocr_fails_so_do_the_figures(self):
        self.client._reply = lambda *_: unreachable()
        requests: list[dict[str, Any]] = [
            {"methods": ["ocr_figures"]},
            {"methods": ["ocr", "ocr_figures"], "overwrite": True},  # an ocr text survives
        ]
        for number, request in enumerate(requests):
            if number:
                self.write_old("10.1039_D3MH02090H")
            with self.subTest(**request):
                self.client.calls.clear()
                methods = request["methods"]
                _, done, outcomes = self.extract(*methods, overwrite=bool(number))
                self.assertEqual(done, [("ocr", "failed"), ("ocr_figures", "failed")])
                self.assertEqual(outcomes[0]["error"], outcomes[1]["error"])
                self.assertEqual(len(self.client.calls), 1)
                self.assert_no_figures_file()

    def test_overwrite_applies_to_the_chosen_methods_only(self):
        self.write_old("10.1039_D3MH02090H")
        self.extract("ocr_figures")
        self.prompts()

        self.extract("ocr_figures", overwrite=True)
        self.assertEqual(self.prompts(), FIGURE_CALLS)
        self.assertEqual(self.ocr_text(), OLD)

        self.extract("ocr", "ocr_figures", overwrite=True)
        self.assertEqual(self.prompts(), ["page", *FIGURE_CALLS])
        self.assertNotEqual(self.ocr_text(), OLD)
        self.assertIn(body_hash(self.ocr_text()), self.text())

    def test_a_document_without_figures_gets_the_same_text(self):
        self.write_old("10.1039_D3MH02090H")
        path = self.ocr_dir / "10.1039_D3MH02090H.md"
        path.write_bytes(OLD.replace(PAGE, "Only text.").encode())
        _, done, _ = self.extract("ocr_figures")

        self.assertEqual((done, self.prompts()), ([("ocr_figures", "written")], []))
        self.assertEqual(body_hash(self.text()), body_hash(self.ocr_text()))
        self.assertEqual(self.read()["summary"]["skipped"], 1)

    def test_repeating_the_ocr_keeps_the_figures_until_they_are_read_again(self):
        self.write_old("10.1039_D3MH02090H")
        self.read()
        before = self.text()
        embedder = FakeEmbedder()
        workspace = self.workspace = self.workspace.replace(
            models=FakeModels(client=None, embedder=embedder, ocr=self.workspace.models.ocr())
        )
        RenditionIndexService(
            workspace.renditions(), embedder, workspace.chunk_store(), WINDOW
        ).index(DOI_B, Rendition.OCR_FIGURES)

        self.extract("ocr", overwrite=True)
        self.assertEqual(self.text(), before)
        documents = {d.doi: d for d in workspace.corpus().list_documents().documents}
        self.assertEqual(documents[DOI_B].renditions["ocr_figures"].indexing.state, "indexed")
        self.assertIs(self.extraction_status().from_earlier_ocr, True)
        self.assertEqual(self.extract("ocr_figures")[1], [("ocr_figures", "skipped")])

        self.prompts()
        self.assertEqual(self.read()["summary"]["written"], 1)
        self.assertEqual(self.prompts(), FIGURE_CALLS)
        self.assertIs(self.extraction_status().from_earlier_ocr, False)

    def test_an_unreachable_server_while_reading_figures_fails_the_rest(self):
        self.write_old("10.1002_adfm.202107862", "10.1039_D3MH02090H")
        self.plain_answers = [unreachable()]
        _, done, outcomes = self.extract("ocr_figures", dois=None)
        self.assertEqual(done, [("ocr_figures", "failed")] * 2)
        self.assertIn("Skipped after earlier failure", outcomes[1]["error"])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(list(self.figures_dir.glob("*")), [])

    def test_ocr_and_figures_are_two_traces_in_one_session(self):
        traces = recording_traces(self, self.client)
        self.extract("ocr_figures")
        self.assertEqual([len(scope.calls) for scope in traces.scopes], [1, 4])
        self.assertEqual(
            {(scope.name, scope.session_id, scope.metadata["doi"]) for scope in traces.scopes},
            {("text-extraction", "op-recorded", DOI_B)},
        )
        sent = [scope.calls[0]["max_tokens"] for scope in traces.scopes]
        self.assertEqual([scope.metadata["max_tokens"] for scope in traces.scopes], sent)


class ReadFiguresTest(FigureFixture):
    def test_blocks_are_added_and_removing_them_gives_the_earlier_text(self):
        self.write_old("10.1039_D3MH02090H")
        result = self.read()

        text = self.text()
        self.assertEqual(text.count(BLOCK), 2)
        frontmatter = text.split("\n---", 1)[0]
        self.assertIn("\ntext_version: 2\nfigures_read: 2\nfigure_values: 4", frontmatter)
        body = without_figure_blocks(text).split("\n---", 1)[1]
        self.assertEqual(body, OLD.split("\n---", 1)[1])
        self.assertEqual(
            result["summary"],
            {
                "total": 1,
                "written": 1,
                "skipped": 0,
                "failed": 0,
                "figures": 2,
                "figure_values": 4,
                "failed_figures": 0,
            },
        )

    def test_a_second_time_changes_nothing(self):
        self.write_old("10.1039_D3MH02090H")
        self.read()
        before, calls = self.text(), len(self.client.calls)

        result = self.read()

        self.assertEqual(result["summary"]["skipped"], 1)
        self.assertEqual((self.text(), len(self.client.calls)), (before, calls))

    def test_a_figure_without_printed_numbers_needs_one_call_and_gets_no_block(self):
        self.write_old("10.1039_D3MH02090H")
        self.plain_answers = ["Pt Ir", "Pt Ir"]
        self.read()

        self.assertEqual(len(self.client.calls), 2)
        self.assertEqual(body_hash(self.text()), body_hash(self.ocr_text()))
        self.assertIn("\nfigures_read: 2\nfigure_values: 0\n", self.text())

    def test_an_answer_cut_off_by_its_length_gives_no_values(self):
        self.write_old("10.1039_D3MH02090H")
        self.plain_answers = [("Pt Ir 31 45", "length")]
        self.read()
        self.assertIn("figure_values: 2\n", self.text())

    def test_a_failed_image_is_reported_and_only_it_is_retried(self):
        self.write_old("10.1039_D3MH02090H")
        self.plain_answers = [answer_timeout()]
        operation = RecordingOperation()
        result = self.read(operation)

        self.assertEqual(result["summary"]["written"], 1)
        self.assertEqual(result["summary"]["failed_figures"], 1)
        self.assertIn('figures_failed: ["1:100_100_500_400"]', self.text())
        self.assertIn("1 image(s) that failed", result["message"])

        self.client.calls.clear()
        self.read()
        self.assertEqual(len(self.client.calls), 2)
        self.assertEqual(self.text().count(BLOCK), 2)
        self.assertNotIn("figures_failed", self.text())
        self.assertIn("\nfigures_read: 2\nfigure_values: 4\n", self.text())

    def test_a_cancel_writes_no_half_document_and_the_next_time_continues(self):
        self.write_old("10.1002_adfm.202107862", "10.1039_D3MH02090H")
        cancel = threading.Event()

        class CancelInTheSecondDocument(RecordingOperation):
            def update(self, **fields):
                super().update(**fields)
                if self.progress_items and "figure 2 of 2" in (fields.get("current") or ""):
                    cancel.set()

            def cancelled(self):
                return cancel.is_set()

        result = self.read(CancelInTheSecondDocument())

        self.assertEqual(result["state"], "cancelled")
        self.assertIn(BLOCK, self.text("10.1002_adfm.202107862"))
        self.assert_no_figures_file()

        summary = self.read()["summary"]
        self.assertEqual((summary["skipped"], summary["written"]), (1, 1))
        self.assertIn(BLOCK, self.text())

    def test_an_unreachable_server_fails_the_rest_without_asking(self):
        self.write_old("10.1002_adfm.202107862", "10.1039_D3MH02090H")
        self.plain_answers = [unreachable()]
        result = self.read()

        self.assertEqual(result["summary"]["failed"], 2)
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(list(self.figures_dir.glob("*")), [])
        self.assertIn("Skipped after earlier failure", self.extraction_status().error)

        self.read()  # a success ends the failure
        self.assertIsNone(self.extraction_status().error)

    def test_an_unreachable_server_does_not_fail_documents_already_done(self):
        self.write_old("10.1002_adfm.202107862", "10.1039_D3MH02090H")
        self.read(dois=[DOI_B])
        self.plain_answers = [unreachable()]
        summary = self.read()["summary"]

        self.assertEqual((summary["failed"], summary["skipped"]), (1, 1))
        self.assertIsNone(self.extraction_status().error)

    def test_only_the_requested_documents_and_each_has_its_trace(self):
        self.write_old("10.1002_adfm.202107862", "10.1039_D3MH02090H")
        traces = recording_traces(self, self.client)
        self.read(dois=[DOI_A])

        self.assert_no_figures_file()
        (scope,) = traces.scopes
        self.assertEqual((scope.name, scope.session_id), ("text-extraction", "op-recorded"))
        self.assertEqual((scope.metadata["doi"], len(scope.calls)), (DOI_A, 4))

    def test_a_document_without_an_ocr_rendition_is_refused(self):
        self.write_old("10.1039_D3MH02090H")
        with self.assertRaisesRegex(ValueError, f"No ocr Rendition for: {DOI_A}"):
            self.read(dois=[DOI_A])

    def test_line_ends_are_kept(self):
        self.write_old("10.1039_D3MH02090H")
        path = self.ocr_dir / "10.1039_D3MH02090H.md"
        path.write_bytes(OLD.replace("\n", "\r\n").encode())
        self.read()
        self.assertNotRegex(self.text(), r"(?<!\r)\n")

    def test_the_ocr_text_and_its_chunk_sets_stay_as_they_are(self):
        self.write_old("10.1039_D3MH02090H")
        embedder = FakeEmbedder()
        workspace = self.workspace.replace(
            models=FakeModels(client=None, embedder=embedder, ocr=self.workspace.models.ocr())
        )
        indexer = RenditionIndexService(
            workspace.renditions(), embedder, workspace.chunk_store(), WINDOW
        )
        indexer.index(DOI_B, Rendition.OCR)

        def states():
            documents = {d.doi: d for d in workspace.corpus().list_documents().documents}
            renditions = documents[DOI_B].renditions
            return [renditions[name].indexing.state for name in ("ocr", "ocr_figures")]

        self.assertEqual(states(), ["indexed", "not_indexed"])
        self.plain_answers = [answer_timeout()]
        self.read()
        self.assertEqual(self.ocr_text(), OLD)
        self.assertEqual(states(), ["indexed", "not_indexed"])

        indexer.index(DOI_B, Rendition.OCR_FIGURES)
        self.assertEqual(states(), ["indexed", "indexed"])
        self.read()  # retries the failed image
        self.assertEqual(states(), ["indexed", "stale"])


class FigureRoutesTest(FigureFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        main.app.state.workspace = lambda: self.workspace
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def wait(self, path):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = self.http.get(path).json()
            if status["state"] != "running":
                return status
            time.sleep(0.02)
        self.fail(f"{path} did not finish")

    def test_start_status_and_refusals(self):
        self.write_old("10.1039_D3MH02090H")
        with self.http:
            self.assertEqual(self.http.get("/extract/figures/status").json()["state"], "idle")
            self.assertEqual(self.http.post("/extract/figures/cancel").status_code, 409)
            refused = self.http.post("/extract/figures", json={"dois": ["10.9999/none"]})
            self.assertEqual(refused.status_code, 400)
            started = self.http.post("/extract/figures", json={})
            self.assertEqual((started.status_code, started.json()["documents"]), (202, 1))
            status = self.wait("/extract/figures/status")
        self.assertEqual(status["state"], "completed", status)
        self.assertEqual(status["summary"]["figure_values"], 4)

    def test_a_running_one_can_be_cancelled(self):
        self.write_old("10.1039_D3MH02090H")
        asked, release = threading.Event(), threading.Event()
        answer = self.answer

        def slow(messages, number):
            asked.set()
            release.wait(5)
            return answer(messages, number)

        self.client._reply = slow
        with self.http:
            self.http.post("/extract/figures", json={})
            self.assertTrue(asked.wait(5))
            busy = self.http.post("/extract/batch", json={"methods": ["pypdf"]})
            self.assertEqual(busy.status_code, 409)
            self.assertEqual(self.http.post("/extract/figures/cancel").status_code, 200)
            release.set()
            status = self.wait("/extract/figures/status")
        self.assertEqual(status["state"], "cancelled")
        self.assert_no_figures_file()

    def test_an_upload_reads_figures_only_for_ocr_figures(self):
        for number, (method, calls) in enumerate([("ocr", 1), ("ocr_figures", 5)]):
            self.client.calls.clear()
            with self.subTest(method), self.http:
                response = self.http.post(
                    "/upload",
                    files=[("files", (f"10.1000_new.{number}.pdf", build_pdf(["x"])))],
                    data={"extract": [method]},
                )
                self.assertEqual(response.json()["extraction"]["status"], "started")
                self.wait("/extract/status")
                self.assertEqual(len(self.client.calls), calls)


class FigureCliTest(FigureFixture):
    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(extract_cli, "workspace_from_args", lambda args: self.workspace),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = extract_cli.main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_ocr_reads_no_figures(self):
        _, out, _ = self.run_cli("--method", "ocr")
        self.assertRegex(out, r"ocr +written 10.1039_D3MH02090H.pdf")
        self.assertEqual(set(self.prompts()), {"page"})

    def test_figures_only_reads_those_of_existing_renditions(self):
        self.write_old("10.1039_D3MH02090H")
        self.plain_answers = [answer_timeout()]
        code, out, _ = self.run_cli("--figures-only", "--dois", DOI_B)
        self.assertEqual(code, 1)
        self.assertIn("2 values from 1 figures, 1 failed", out)
        code, out, _ = self.run_cli("--figures-only")
        self.assertEqual(code, 0)
        self.assertEqual(self.text().count(BLOCK), 2)
        self.assertEqual(self.run_cli("--figures-only", "--dois", "10.9999/none")[0], 2)


if __name__ == "__main__":
    unittest.main()
