"""The one-off migration that splits the files in `ocr/` into an `ocr` and an `ocr_figures` text,
through its command, and the guard that refuses OCR until it was run."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from analysis import finding_key
from corpus import RenditionStore, SourceText
from fastapi.testclient import TestClient
from indexing import ChunkSet, InMemoryChunkStore
from infra.background_operations import KINDS, BackgroundOperations
from infra.errors import ServiceUnavailable
from pipeline import PipelineRequest
from pipeline import start as start_pipeline
from text_extraction import (
    BatchExtractionRequest,
    FigureReadingRequest,
    OcrService,
    start,
    start_figures,
)
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import MemoryStorage, Workspace

import analyze_cli
import main
from tests.fakes import (
    CHUNK_VERSIONS,
    OCR_PARAMETERS,
    WINDOW,
    FakeChatClient,
    FakeModels,
    RecordingOperation,
    cli_workspace,
)
from tests.test_markdown_extraction_service import build_pdf
from tests.test_retrieval import FakeEmbedder

DOI, STEM = "10.1039/d3mh02090h", "10.1039_D3MH02090H"
OTHER_DOI, OTHER_STEM = "10.1002/adfm.202107862", "10.1002_adfm.202107862"

HEAD = '---\nsource: "x.pdf"\nmethod: "ocr"\npage_count: 1\nmodel: "ocr-a"\n'
BODY = '\n\n# x\n\n## Page 1\n\nIntro.\n\n<img src="images/bbox_100_100_500_400.jpg" />\n\nFig. 1\n'
READ_BODY = BODY.replace(
    '.jpg" />', '.jpg" />\n\n<figure-values>\nChart title: T\n- Pt: 31\n</figure-values>'
)
AT = 'extracted_at: "2026-12-01"\n'

# As Text Extraction wrote them, without and with its text_version.
PLAIN = f"{HEAD}{AT}---{BODY}"
PLAIN_V2 = f"{HEAD}text_version: 2\n{AT}---{BODY}"
# What "Read figures" made of either: text_version is at the end, moved there or added.
READ = f"{HEAD}{AT}text_version: 2\nfigures_read: 1\nfigure_values: 1\n---{READ_BODY}"
READ_NO_VALUES = f"{HEAD}{AT}text_version: 2\nfigures_read: 1\nfigure_values: 0\n---{BODY}"
READ_FAILED = (
    f"{HEAD}{AT}text_version: 2\nfigures_read: 0\nfigure_values: 0\n"
    f'figures_failed: ["1:100_100_500_400"]\n---{BODY}'
)


def crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class MigrationFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.extracted = self.root / "data", self.root / "extracted"
        self.ocr = self.extracted / "ocr"
        self.source.mkdir()
        self.ocr.mkdir(parents=True)
        for stem in (STEM, OTHER_STEM):
            (self.source / f"{stem}.pdf").write_bytes(build_pdf(["Pt 31"]))
        self.chunks = InMemoryChunkStore()
        self.storage = MemoryStorage(chunks=self.chunks)
        self.client = FakeChatClient(lambda *_: "Pt\n31")
        self.workspace = Workspace(
            source_root=self.source,
            extracted_root=self.extracted,
            ground_truth=None,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(
                client=None,
                embedder=FakeEmbedder(),
                ocr=OcrService(client=self.client, model_name="ocr-a", **OCR_PARAMETERS),
            ),
            storage=self.storage,
        )

    def put(self, text: str, stem: str = STEM, *, indexed_as: str | None = None) -> None:
        """A file in the old layout; `indexed_as` is the text its Chunk Set was cut from."""
        (self.ocr / f"{stem}.md").write_bytes(text.encode())
        if indexed_as is not None:
            doi = {STEM: DOI, OTHER_STEM: OTHER_DOI}[stem]
            chunk_set = ChunkSet(version=WINDOW, embedding_model=FakeEmbedder().model_name)
            self.chunks.record_index(
                doi, f"{stem}.pdf", Rendition.OCR, chunk_set, "indexed", 1, sha(indexed_as)
            )
            self.chunks.chunks[(doi, Rendition.OCR, chunk_set.id)] = [
                SimpleNamespace(embedding=[1.0])
            ]

    def source_text(self, text: str) -> SourceText:
        """What a run records about this text."""
        store = RenditionStore(root=self.root / "earlier")
        folder = store.directory(Rendition.OCR)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{STEM}.md").write_bytes(text.encode())
        return store.read(DOI, Rendition.OCR).source_text

    def files(self) -> dict[str, str]:
        """Every file below `ocr/`."""
        return {
            path.relative_to(self.ocr).as_posix(): path.read_bytes().decode()
            for path in self.ocr.rglob("*")
            if path.is_file()
        }

    def migrate(self, *args: str, backend=None, storage=None) -> tuple[int, str]:
        """(exit code, everything printed); `backend` answers the status requests."""

        def unreachable(request):
            raise httpx.ConnectError("refused", request=request)

        client = backend or httpx.Client(
            transport=httpx.MockTransport(unreachable), base_url="http://backend"
        )
        out = io.StringIO()
        with (
            cli_workspace(storage=storage or self.storage),
            patch.object(analyze_cli, "_backend", lambda url: client),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            code = analyze_cli.main(
                ["migrate-ocr-renditions", "--extracted-root", str(self.extracted), *args]
            )
        return code, out.getvalue()

    def assert_refused(self, *args: str, **kwargs) -> str:
        """Nothing is written, also with --apply."""
        before = self.files()
        code, out = self.migrate("--apply", *args, **kwargs)
        self.assertEqual(code, 1, out)
        self.assertEqual(self.files(), before)
        self.assertIn("othing was written", out)
        return out


class SplitTest(MigrationFixture):
    def test_figures_read_gives_the_earlier_text_and_one_with_figures(self):
        cases = {
            "values": (READ, PLAIN),
            "no values": (READ_NO_VALUES, PLAIN),
            "failed images": (READ_FAILED, PLAIN),
            "text_version moved": (READ, PLAIN_V2),
            "CRLF": (crlf(READ), crlf(PLAIN)),
            "CRLF, text_version moved": (crlf(READ), crlf(PLAIN_V2)),
        }
        for name, (now, earlier) in cases.items():
            with self.subTest(name):
                self.setUp()
                self.put(now, indexed_as=earlier)
                code, out = self.migrate("--apply")

                self.assertEqual(code, 0, out)
                files = self.files()
                self.assertEqual(files.pop(f"plain/{STEM}.md"), earlier)
                self.assertEqual(files.pop(f"before-migration/{STEM}.md"), now)
                figures = files.pop(f"figures/{STEM}.md")
                self.assertEqual(files, {})
                newline = "\r\n" if "CRLF" in name else "\n"
                self.assertEqual(
                    figures.partition(f"{newline}---")[2], now.partition(f"{newline}---")[2]
                )
                self.assertIn(f'{newline}method: "ocr_figures"{newline}', figures)
                self.assertNotIn('"ocr"', figures)

    def test_a_text_version_text_extraction_wrote_stays(self):
        self.put(
            READ.replace("text_version: 2\n", "").replace(AT, f"text_version: 2\n{AT}"),
            indexed_as=PLAIN_V2,
        )
        self.assertEqual(self.migrate("--apply")[0], 0)
        self.assertEqual(self.files()[f"plain/{STEM}.md"], PLAIN_V2)

    def test_figures_not_read_moves_the_file(self):
        self.put(crlf(PLAIN_V2), indexed_as=crlf(PLAIN_V2))
        code, _ = self.migrate("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(
            self.files(),
            dict.fromkeys(
                (f"plain/{STEM}.md", f"before-migration/{STEM}.md"),
                crlf(PLAIN_V2),
            ),
        )

    def test_the_documents_are_indexed_again_and_not_from_an_earlier_ocr(self):
        self.put(crlf(READ), indexed_as=crlf(PLAIN))
        self.migrate("--apply")

        documents = {d.doi: d for d in self.workspace.corpus().list_documents().documents}
        renditions = documents[DOI].renditions
        self.assertEqual(renditions["ocr"].indexing.state, "indexed")
        self.assertIs(renditions["ocr_figures"].extraction.from_earlier_ocr, False)

    def test_findings_of_the_ocr_text_keep_their_key(self):
        def key(text):
            return finding_key(
                DOI,
                Property.OVERPOTENTIAL,
                AnalysisMethod.PROMPTED,
                Rendition.OCR,
                "model",
                "prompt",
                temperature=0,
                max_tokens=100,
                text_hash=text.text_hash,
            )

        for earlier in (PLAIN, PLAIN_V2):
            with self.subTest(earlier=earlier):
                self.setUp()
                self.put(crlf(READ), indexed_as=crlf(earlier))
                self.migrate("--apply")
                now = RenditionStore(root=self.extracted).read(DOI, Rendition.OCR).source_text
                self.assertEqual(key(now), key(self.source_text(earlier)))

    def test_read_figures_skips_the_migrated_files_but_retries_failed_images(self):
        self.put(READ, indexed_as=PLAIN)
        self.put(READ_FAILED, OTHER_STEM, indexed_as=PLAIN)
        self.migrate("--apply")

        launch = start_figures(FigureReadingRequest())(self.workspace)
        summary = launch.work(RecordingOperation())["summary"]
        self.assertEqual((summary["skipped"], summary["written"]), (1, 1))


class ChecksTest(MigrationFixture):
    def test_a_dry_run_writes_nothing(self):
        self.put(READ, indexed_as=PLAIN)
        self.put(PLAIN, OTHER_STEM, indexed_as=PLAIN)
        before = self.files()
        code, out = self.migrate()

        self.assertEqual((code, self.files()), (0, before))
        self.assertEqual([p.name for p in self.ocr.iterdir() if p.is_dir()], [])
        self.assertIn("2 files", out)
        self.assertIn("--apply", out)

    def test_a_mismatch_stops_every_file(self):
        self.put(READ, indexed_as=PLAIN + "other")
        self.put(READ, OTHER_STEM, indexed_as=PLAIN)
        out = self.assert_refused()
        self.assertIn(f"{STEM}.md", out)
        self.assertNotIn(f"{OTHER_STEM}.md", out)
        self.assertEqual(self.migrate()[0], 1)

        # The way out: put the backup's version there and run it again.
        self.put(PLAIN + "other")
        self.assertEqual(self.migrate("--apply")[0], 0)
        self.assertNotIn(f"figures/{STEM}.md", self.files())

    def test_a_document_without_a_stored_hash_is_listed_and_migrated(self):
        self.put(READ)
        self.put(PLAIN, "notes")
        code, out = self.migrate("--apply")
        self.assertEqual(code, 0)
        self.assertRegex(out, rf"(?s)[Nn]ot checked.*{STEM}\.md.*notes\.md")
        self.assertEqual(self.files()[f"plain/{STEM}.md"], PLAIN)
        self.assertEqual(self.files()["plain/notes.md"], PLAIN)

    def test_a_stale_file_whose_figures_were_not_read_is_only_reported(self):
        self.put(PLAIN, indexed_as=PLAIN + "other")
        code, out = self.migrate("--apply")
        self.assertEqual(code, 0)
        self.assertRegex(out, rf"(?s)Stale.*{STEM}\.md")

    def test_a_difference_to_the_backup_stops_and_a_missing_file_is_listed(self):
        backup = self.root / "backup"
        backup.mkdir()
        self.put(READ, indexed_as=PLAIN)
        self.put(PLAIN, OTHER_STEM, indexed_as=PLAIN)
        (backup / f"{STEM}.md").write_text("other", newline="")
        out = self.assert_refused("--compare-with", str(backup))
        self.assertIn(f"{STEM}.md", out)

        (backup / f"{STEM}.md").write_text(PLAIN, newline="")
        code, out = self.migrate("--apply", "--compare-with", str(backup))
        self.assertEqual(code, 0)
        self.assertIn(f"{OTHER_STEM}.md", out)

    def test_the_backup_tells_a_moved_text_version_without_a_stored_hash(self):
        backup = self.root / "backup"
        backup.mkdir()
        self.put(READ)
        (backup / f"{STEM}.md").write_text(PLAIN_V2, newline="")
        self.assertEqual(self.migrate("--apply", "--compare-with", str(backup))[0], 0)
        self.assertEqual(self.files()[f"plain/{STEM}.md"], PLAIN_V2)

    def test_a_folder_that_does_not_exist_stops(self):
        self.put(READ, indexed_as=PLAIN)
        self.assert_refused("--compare-with", str(self.root / "missing"))
        self.extracted = self.root / "missing"
        self.assertEqual(self.migrate()[0], 1)

    def test_a_target_with_other_content_stops(self):
        for folder in ("plain", "figures", "before-migration"):
            with self.subTest(folder):
                self.setUp()
                self.put(READ, indexed_as=PLAIN)
                (self.ocr / folder).mkdir()
                (self.ocr / folder / f"{STEM}.md").write_text("other")
                self.assertIn(folder, self.assert_refused())

    def test_neo4j_not_reachable_stops(self):
        class Down(MemoryStorage):
            def chunk_store(self, doi_overrides):
                raise ServiceUnavailable("Neo4j is down")

        self.put(READ, indexed_as=PLAIN)
        self.assertIn("Neo4j is down", self.assert_refused(storage=Down()))

    def test_neo4j_is_only_read(self):
        args = analyze_cli.build_parser().parse_args(
            ["migrate-ocr-renditions", "--apply", "--extracted-root", str(self.extracted)]
        )
        with patch.dict(os.environ, {"NEO4J_PASS": "x"}):
            storage = analyze_cli.workspace_from_args(args).storage
            self.assertFalse(storage._connect({}).apply_schema)

    def test_runs_that_used_figure_values_are_reported(self):
        def run(run_id, rendition, documents):
            return SimpleNamespace(id=run_id, rendition=rendition, figure_documents=documents)

        self.put(READ, indexed_as=PLAIN)
        runs = [
            run("run-with", Rendition.OCR, 2),
            run("run-without", Rendition.OCR, 0),
            run("run-figures", Rendition.OCR_FIGURES, 2),
        ]
        storage = MemoryStorage(SimpleNamespace(list_runs=lambda: runs), self.chunks)
        code, out = self.migrate(storage=storage)
        self.assertEqual(code, 0)
        self.assertIn("run-with", out)
        self.assertNotIn("run-without", out)
        self.assertNotIn("run-figures", out)

    def test_a_running_operation_of_any_kind_stops(self):
        self.put(READ, indexed_as=PLAIN)
        for kind in KINDS:
            with self.subTest(kind):
                operations = BackgroundOperations()
                operations.status(kind)["state"] = "running"
                main.app.state.operations = operations
                out = self.assert_refused(backend=TestClient(main.app))
                self.assertIn(KINDS[kind].running_name, out)

    def test_one_status_that_fails_does_not_hide_a_running_operation(self):
        self.put(READ, indexed_as=PLAIN)

        def answer(request):
            if request.url.path == "/extract/figures/status":
                return httpx.Response(200, json={"state": "running"})
            raise httpx.ReadTimeout("slow", request=request)

        backend = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://backend")
        self.assertIn("Reading figures is running", self.assert_refused(backend=backend))

    def test_a_server_that_is_not_the_backend_is_reported(self):
        self.put(READ, indexed_as=PLAIN)
        transport = httpx.MockTransport(lambda request: httpx.Response(404))
        backend = httpx.Client(transport=transport, base_url="http://backend")
        code, out = self.migrate(backend=backend)
        self.assertEqual(code, 0)
        self.assertIn("could not be asked", out)

    def test_an_idle_backend_or_none_lets_it_continue(self):
        self.put(READ, indexed_as=PLAIN)
        main.app.state.operations = BackgroundOperations()
        code, out = self.migrate(backend=TestClient(main.app))
        self.assertEqual(code, 0)
        self.assertNotIn("could not be", out)
        code, out = self.migrate()
        self.assertEqual(code, 0)
        self.assertIn("could not be asked", out)


class RepeatTest(MigrationFixture):
    def test_an_interrupted_run_can_be_repeated(self):
        """It is stopped at every rename and every removal in turn."""
        for stop_at in range(1, 9):
            with self.subTest(stop_at=stop_at):
                self.setUp()
                self.put(READ, indexed_as=PLAIN)
                self.put(PLAIN, OTHER_STEM, indexed_as=PLAIN)
                steps = 0
                replace, unlink = os.replace, Path.unlink

                def step():
                    nonlocal steps
                    steps += 1
                    if steps == stop_at:
                        raise KeyboardInterrupt

                def stopping_replace(*args):
                    step()
                    return replace(*args)

                def stopping_unlink(path, *args, **kwargs):
                    step()
                    return unlink(path, *args, **kwargs)

                with (
                    patch("os.replace", stopping_replace),
                    patch.object(Path, "unlink", stopping_unlink),
                    contextlib.suppress(KeyboardInterrupt),
                ):
                    self.migrate("--apply")
                for stem, text in ((STEM, READ), (OTHER_STEM, PLAIN)):
                    files = self.files()
                    kept = files.get(f"{stem}.md"), files.get(f"before-migration/{stem}.md")
                    self.assertIn(text, kept)

                code, out = self.migrate("--apply")
                self.assertEqual(code, 0, out)
                files = self.files()
                figures = files.pop(f"figures/{STEM}.md")
                self.assertIn("<figure-values>", figures)
                self.assertEqual(
                    files,
                    {
                        f"plain/{STEM}.md": PLAIN,
                        f"plain/{OTHER_STEM}.md": PLAIN,
                        f"before-migration/{STEM}.md": READ,
                        f"before-migration/{OTHER_STEM}.md": PLAIN,
                    },
                )
        self.assertEqual(steps, 7)  # 2 copies, 3 new files, 2 originals: the last was not stopped

    def test_a_file_changed_meanwhile_is_not_removed(self):
        self.put(READ, indexed_as=PLAIN)
        replace = os.replace

        def replace_and_change(*args):
            replace(*args)
            self.put(READ + "newer")

        with patch("os.replace", replace_and_change):
            code, out = self.migrate("--apply")
        self.assertEqual(code, 1)
        self.assertIn(f"{STEM}.md changed", out)
        self.assertEqual(self.files()[f"{STEM}.md"], READ + "newer")

    def test_a_second_run_has_nothing_to_do(self):
        self.put(READ, indexed_as=PLAIN)
        self.migrate("--apply")
        before = self.files()
        code, out = self.migrate("--apply")
        self.assertEqual((code, self.files()), (0, before))
        self.assertIn("Nothing to migrate", out)


class GuardTest(MigrationFixture):
    def assert_guarded(self, setup):
        with self.assertRaisesRegex(ValueError, "migrate-ocr-renditions"):
            setup(self.workspace)

    def test_ocr_and_figures_are_refused_until_the_files_are_migrated(self):
        self.put(PLAIN)
        for methods in (["ocr"], ["ocr_figures"], ["pypdf", "ocr"]):
            with self.subTest(methods):
                self.assert_guarded(start(BatchExtractionRequest(methods=methods)))
        self.assert_guarded(start_figures(FigureReadingRequest()))
        for rendition in ("ocr", "ocr_figures"):
            request = PipelineRequest(renditions=[rendition], methods=["prompted"], dois=[DOI])
            with patch.object(Workspace, "prompt_set_repository"):
                self.assert_guarded(start_pipeline(request))
        self.assertEqual(self.client.calls, [])

        start(BatchExtractionRequest(methods=["pypdf"]))(self.workspace)
        self.migrate("--apply")
        start(BatchExtractionRequest(methods=["ocr"]))(self.workspace)

    def test_the_backend_warns_at_start(self):
        with patch.dict(os.environ, {"EXTRACTION_OUTPUT_ROOT": str(self.extracted)}):
            with self.assertNoLogs("main", "WARNING"), TestClient(main.app):
                pass
            self.put(PLAIN)
            with self.assertLogs("main", "WARNING") as logs, TestClient(main.app):
                pass
        self.assertIn("migrate-ocr-renditions", logs.output[0])


if __name__ == "__main__":
    unittest.main()
