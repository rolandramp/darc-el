"""Choosing the Chunk version for Indexing, an Analysis Run, a Prompt Trial and the pipeline,
over HTTP and in the CLI."""

import contextlib
import csv
import io
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from indexing import ChunkSet
from vocabulary import AnalysisMethod, Rendition

import analyze_cli
import main
from tests.fakes import SMALL, TWO_CHUNK_VERSIONS, WINDOW_SET, FakeModels, cli_workspace, markdown
from tests.paths import REPO_ROOT
from tests.test_pipeline import GROUND_TRUTH, A, PipelineFixture
from tests.test_retrieval import PAGES
from tests.typed import present

SMALL_SET = ChunkSet(version=SMALL, embedding_model="fake-embed")
UNKNOWN = "no Chunk version 'nope'; there are: window-1200-150, small"


class ChoiceFixture(PipelineFixture):
    def setUp(self):
        super().setUp()
        (self.extracted / "ocr" / "plain").mkdir(parents=True)
        (self.extracted / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown(PAGES), encoding="utf-8"
        )

    def workspace(self):
        return super().workspace().replace(chunk_versions=TWO_CHUNK_VERSIONS)

    def counts(self):
        """Chunks of Document A in the default and in the small set."""
        return tuple(self.chunks.count(A, Rendition.OCR, s) for s in (WINDOW_SET, SMALL_SET))


class RouteFixture(ChoiceFixture):
    def setUp(self):
        super().setUp()
        config = str(REPO_ROOT / "config" / "llm_models.yaml")
        main.initialize_app_state(main.app, main.load_llm_registry_config(config))
        main.app.state.workspace = self.workspace
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        client = TestClient(main.app)
        self.http = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

    def finish(self, path):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.http.get(path).json()
            if status["state"] != "running":
                self.assertEqual(status["state"], "completed", status)
                return status
            time.sleep(0.02)
        raise AssertionError(f"never finished: {status}")

    def start_run(self, **request):
        body = {"method": "retrieval", "properties": ["overpotential"], "dois": [A]} | request
        response = self.http.post("/analysis/runs", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.finish("/analysis/status")
        return response.json()["run"]["id"]


class ChunkVersionRouteTest(RouteFixture):
    def test_lists_the_versions_with_their_values_and_the_default(self):
        body = self.http.get("/chunk-versions").json()
        self.assertEqual(body["default"], "window-1200-150")
        self.assertEqual(body["embedding_model"], "fake-embed")
        self.assertIsNone(body["embedding_error"])
        self.assertEqual(
            body["versions"][1],
            {
                "name": "small",
                "cutter": "window",
                "size": 600,
                "overlap": 150,
                "cleanup": False,
                "context": False,
                "chunk_set": SMALL_SET.id,
            },
        )

    def test_the_versions_are_listed_without_an_embedding_model(self):
        main.app.state.workspace = lambda: self.workspace().replace(models=FakeModels(self.client))
        body = self.http.get("/chunk-versions").json()
        self.assertEqual([v["name"] for v in body["versions"]], ["window-1200-150", "small"])
        self.assertIsNone(body["versions"][0]["chunk_set"])
        self.assertIn("No embedding model configured", body["embedding_error"])

    def test_an_unreadable_versions_file_is_502_and_named(self):
        missing = self.root / "missing.yaml"
        main.app.state.workspace = lambda: self.workspace().replace(chunk_versions=missing)
        response = self.http.get("/chunk-versions")
        self.assertEqual(response.status_code, 502)
        self.assertIn("missing.yaml", response.json()["detail"])

    def test_indexing_cuts_the_chosen_version_and_the_default_without_one(self):
        self.http.post("/renditions/index", json={"chunking": "small"})
        self.assertEqual(self.finish("/renditions/index/status")["chunk_version"], "small")
        self.assertEqual(self.counts(), (0, 3))
        self.http.post("/renditions/index", json={})
        status = self.finish("/renditions/index/status")
        self.assertEqual(status["chunk_version"], "window-1200-150")
        self.assertEqual(self.counts(), (3, 3))

    def test_runs_with_different_versions_keep_their_own_results(self):
        default, small = self.start_run(), self.start_run(chunking="small")
        runs = {run["id"]: run for run in self.http.get("/analysis/runs").json()["runs"]}
        self.assertEqual(runs[default]["chunk_version"], "window-1200-150")
        self.assertEqual(runs[small]["chunk_version"], "small")
        self.assertEqual(runs[small]["summary"]["analysed"], 1)
        settings = []
        for run_id in (default, small):
            findings = self.http.get(f"/analysis/runs/{run_id}/findings").json()["findings"]
            settings += [finding["settings"] for finding in findings]
        self.assertEqual(
            settings,
            [
                "top_k=8;chunks=1200/150;embedding=fake-embed",
                "top_k=8;chunks=600/150;embedding=fake-embed",
            ],
        )
        self.assertEqual(self.counts(), (3, 3))

    def test_every_csv_export_carries_the_version(self):
        ids = [self.start_run(), self.start_run(chunking="small")]

        def versions(response):
            self.assertEqual(response.status_code, 200, response.text)
            rows = csv.DictReader(io.StringIO(response.text))
            return {row["run_id"]: row["chunk_version"] for row in rows}

        expected = {ids[0]: "window-1200-150", ids[1]: "small"}
        single = self.http.get(f"/analysis/runs/{ids[1]}/findings.csv")
        self.assertEqual(versions(single), {ids[1]: "small"})
        for path in (
            "/corpus/export?format=findings.csv",
            "/benchmark?format=csv",
            "/benchmark?format=documents.csv",
        ):
            with self.subTest(path):
                self.assertEqual(versions(self.http.post(path, json={"run_ids": ids})), expected)

    def test_the_reporting_matrix_names_the_versions_when_they_differ(self):
        ids = [self.start_run(), self.start_run(chunking="small")]

        def cells(run_ids):
            response = self.http.post("/corpus/export?format=matrix.csv", json={"run_ids": run_ids})
            return [c for c in response.text.splitlines()[0].split(",") if "retrieval" in c]

        self.assertEqual(
            cells(ids),
            [
                "overpotential:retrieval:ocr:window-1200-150",
                "overpotential:retrieval:ocr:small",
            ],
        )
        self.assertEqual(cells(ids[1:]), ["overpotential:retrieval:ocr"])

    def test_a_trial_searches_the_chosen_version(self):
        body = {"doi": A, "property": "overpotential", "method": "retrieval", "chunking": "small"}
        response = self.http.post("/analysis/trial", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["chunk_version"], "small")
        self.assertEqual(self.counts(), (0, 3))

    def test_the_pipeline_indexes_and_analyses_the_chosen_version(self):
        body = {"dois": [A], "properties": ["overpotential"], "chunking": "small"}
        response = self.http.post("/pipeline", json=body)
        self.assertEqual(response.status_code, 202, response.text)
        self.finish("/pipeline/status")
        self.assertEqual(self.counts(), (0, 3))
        self.assertEqual(
            {run.method: run.chunk_version for run in self.store.list_runs()},
            {AnalysisMethod.PROMPTED: None, AnalysisMethod.RETRIEVAL: "small"},
        )

    def test_an_unknown_version_is_refused_before_any_work(self):
        trial = {"doi": A, "property": "overpotential", "method": "retrieval"}
        for path, body in (
            ("/renditions/index", {}),
            ("/analysis/runs", {"method": "retrieval"}),
            ("/analysis/trial", trial),
            ("/pipeline", {}),
        ):
            with self.subTest(path):
                response = self.http.post(path, json=body | {"chunking": "nope"})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()["detail"], UNKNOWN)
        self.assertEqual((self.counts(), self.store.list_runs()), ((0, 0), []))
        self.assertEqual((self.client.calls, self.ocr.calls), ([], 0))
        self.assertIsNone(main.app.state.operations.busy())

    def test_the_prompted_method_ignores_the_version(self):
        run_id = self.start_run(method="prompted", chunking="nope")
        self.assertIsNone(present(self.store.get_run(run_id)).chunk_version)
        trial = {"doi": A, "property": "overpotential", "chunking": "nope"}
        self.assertEqual(self.http.post("/analysis/trial", json=trial).status_code, 200)


class CliFixture(ChoiceFixture):
    def run_cli(self, command, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        workspace = self.workspace()
        with (
            cli_workspace(
                source_root=self.source,
                models=workspace.models,
                storage=workspace.storage,
                prompt_sets=self.prompt_sets,
                chunk_versions=TWO_CHUNK_VERSIONS,
                ground_truth=GROUND_TRUTH,
            ),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = analyze_cli.main([command, "--extracted-root", str(self.extracted), *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def commands(self):
        out = ("--out", str(self.root / "out"))
        return {
            "index": ("--dois", A),
            "run": ("--method", "retrieval", "--dois", A, *out),
            "trial": ("--method", "retrieval", "--doi", A, "--property", "overpotential"),
            "pipeline": ("--dois", A, *out),
        }


class ChunkVersionCliTest(CliFixture):
    def test_every_command_uses_the_chosen_version(self):
        for command, args in self.commands().items():
            with self.subTest(command):
                self.chunks.chunks.clear()
                code, _, err = self.run_cli(command, *args, "--chunking", "small")
                self.assertEqual(code, 0, err)
                self.assertEqual(self.counts(), (0, 3))

    def test_an_unknown_version_exits_2_and_names_the_known_ones(self):
        for command, args in self.commands().items():
            with self.subTest(command):
                code, out, err = self.run_cli(command, *args, "--chunking", "nope")
                self.assertEqual((code, out), (2, ""))
                self.assertIn(UNKNOWN, err)
        self.assertEqual((self.counts(), self.client.calls), ((0, 0), []))


if __name__ == "__main__":
    unittest.main()
