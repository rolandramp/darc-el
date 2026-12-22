"""The Analysis Run's Background Operation, started without HTTP and run with a recording fake,
and `analyze run`, which runs the same operation."""

import contextlib
import io
import re
import unittest

import analysis
from analysis import AnalysisRunRequest
from infra.errors import NotConfigured
from workspace import MemoryStorage, Workspace

import analyze_cli
from tests.fakes import CHUNK_VERSIONS, FakeModels, RecordingOperation, cli_workspace
from tests.test_analysis_run_service import GROUND_TRUTH, A, B, RunFixture


class AnalysisRunOperationTest(RunFixture):
    def setUp(self):
        super().setUp()
        self.workspace = Workspace(
            source_root=self.root / "data",
            extracted_root=self.root / "extracted",
            prompt_sets=self.prompt_sets,
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(self.client),
            storage=MemoryStorage(self.store),
        )

    def launch(self, **request):
        return analysis.start(AnalysisRunRequest(**request))(self.workspace)

    def test_setup_plans_the_run_and_describes_the_launch(self):
        launch = self.launch(properties=["overpotential"])

        run_id = launch.fields["run_id"]
        self.assertEqual(launch.message, "Analysis Run started.")
        self.assertEqual(
            launch.fields,
            {
                "run_id": run_id,
                "started_at": launch.fields["started_at"],
                "method": "prompted",
                "rendition": "ocr",
                "model": "m",
                "done": 0,
                "total": 2,
                "recent": [],
                "summary": None,
                "langfuse_session_url": None,
            },
        )
        self.assertEqual(launch.reply["status"], "started")
        run = launch.reply["run"]
        self.assertEqual((run["id"], run["dois"], run["state"]), (run_id, [A, B], "running"))
        self.assertEqual(run["summary"], {"total": 2, "analysed": 0, "reused": 0, "failed": 0})
        self.assertEqual(self.store.list_runs(), [])

    def test_work_reports_each_finding_and_stores_the_run(self):
        operation = RecordingOperation()
        launch = self.launch(properties=["overpotential"])
        result = launch.work(operation)

        self.assertEqual(
            [(i["done"], i["total"], i["current"]) for i in operation.progress_items],
            [(1, 2, f"{A}:overpotential"), (2, 2, f"{B}:overpotential")],
        )
        first = operation.progress_items[0]["outcome"]
        self.assertEqual(
            (first["doi"], first["property"], first["status"], first["reported"]),
            (A, "overpotential", "analysed", True),
        )
        self.assertEqual(
            result,
            {
                "state": "completed",
                "summary": {"total": 2, "analysed": 2, "reused": 0, "failed": 0},
                "message": "2 analysed, 0 reused, 0 failed.",
            },
        )
        stored = self.store.get_run(launch.fields["run_id"])
        self.assertEqual(stored.state, "completed")
        self.assertEqual(len(self.store.run_findings(stored.id)), 2)

    def test_stored_findings_are_reused_unless_overwrite(self):
        self.launch(properties=["overpotential"]).work(RecordingOperation())

        again = self.launch(properties=["overpotential"]).work(RecordingOperation())
        overwritten = self.launch(properties=["overpotential"], overwrite=True).work(
            RecordingOperation()
        )

        self.assertEqual(again["summary"]["reused"], 2)
        self.assertEqual(overwritten["summary"]["analysed"], 2)

    def test_cancelling_stops_after_the_finding_being_worked_on(self):
        operation = RecordingOperation(cancel_after=1)
        launch = self.launch(properties=["overpotential"])
        result = launch.work(operation)

        self.assertEqual(len(operation.progress_items), 1)
        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(result["message"], "Run cancelled.")
        self.assertEqual(result["summary"]["analysed"], 1)
        self.assertEqual(self.store.get_run(launch.fields["run_id"]).state, "cancelled")

    def test_nothing_to_analyse_is_refused_before_anything_runs(self):
        with self.assertRaisesRegex(ValueError, "no Documents to analyse"):
            self.launch(rendition="pypdf")
        self.assertEqual(self.store.list_runs(), [])

    def test_retrieval_without_an_embedding_model_is_refused(self):
        with self.assertRaises(NotConfigured):
            self.launch(method="retrieval")
        with self.assertRaisesRegex(NotConfigured, "No embedding model configured"):
            analysis.start(AnalysisRunRequest(method="retrieval"), retrieval=True)(self.workspace)


class AnalyzeRunCliOutputTest(RunFixture):
    """`analyze run` prints the plan, a line per Finding and the outcome."""

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        out = self.root / "runs"
        with (
            cli_workspace(
                models=FakeModels(self.client),
                ground_truth=GROUND_TRUTH,
                prompt_sets=self.prompt_sets,
            ),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = analyze_cli.main(
                [
                    "run",
                    "--no-store",
                    "--extracted-root",
                    str(self.root / "extracted"),
                    "--out",
                    str(out),
                    *args,
                ]
            )
        return code, stdout.getvalue().splitlines(), stderr.getvalue()

    def test_prints_the_plan_each_finding_and_the_outcome(self):
        code, lines, _ = self.run_cli("--properties", "overpotential")

        self.assertEqual(code, 0)
        self.assertEqual(len(lines), 4, lines)
        match = re.fullmatch(r"run (\w{12}): 2 Documents x 1 Properties, prompted/ocr, m", lines[0])
        self.assertIsNotNone(match, lines[0])
        run_id = match.group(1)
        self.assertRegex(
            lines[1],
            rf"^\[1/2\] analysed {re.escape(A)} overpotential reported=True verified=True"
            r"( \(\d+s\))?$",
        )
        self.assertRegex(
            lines[2],
            rf"^\[2/2\] analysed {re.escape(B)} overpotential reported=False verified=True"
            r"( \(\d+s\))?$",
        )
        csv = self.root / "runs" / f"{run_id}.csv"
        self.assertEqual(lines[3], f"completed: 2 analysed, 0 reused, 0 failed. Findings: {csv}")
        self.assertTrue(csv.exists())
        self.assertTrue((self.root / "runs" / f"{run_id}.json").exists())

    def test_a_failed_finding_is_printed_with_its_error_and_exits_1(self):
        code, lines, _ = self.run_cli(
            "--properties", "overpotential", "--dois", "10.1038/s41563-019-0535-9"
        )

        self.assertEqual(code, 1)
        self.assertRegex(
            lines[1],
            r"^\[1/1\] failed   10\.1038/s41563-019-0535-9 overpotential  .*no ocr Rendition",
        )
        self.assertRegex(lines[2], r"^completed: 0 analysed, 0 reused, 1 failed\. Findings: ")

    def test_nothing_to_analyse_exits_2(self):
        code, lines, err = self.run_cli("--rendition", "pypdf")

        self.assertEqual((code, lines), (2, []))
        self.assertIn("no Documents to analyse", err)

    def test_retrieval_without_an_embedding_model_exits_2(self):
        code, lines, err = self.run_cli("--method", "retrieval")

        self.assertEqual((code, lines), (2, []))
        self.assertIn("No embedding model configured", err)


if __name__ == "__main__":
    unittest.main()
