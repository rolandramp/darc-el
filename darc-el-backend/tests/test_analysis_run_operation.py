"""The Analysis Run's Background Operation, started without HTTP and run with a recording fake,
and `analyze run`, which runs the same operation."""

import contextlib
import io
import json
import re
import unittest
from unittest.mock import patch

import analysis
from analysis import AnalysisRunRequest
from infra.errors import NotConfigured, ServiceUnavailable
from vocabulary import Property
from workspace import MemoryStorage, Workspace

import analyze_cli
from tests.fakes import CHUNK_VERSIONS, FakeModels, RecordingOperation, cli_workspace
from tests.test_analysis_run_service import GROUND_TRUTH, A, B, RunFixture, save_stricter
from tests.typed import present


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
        stored = present(self.store.get_run(launch.fields["run_id"]))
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

    def test_ask_again_never_reuses_nor_replaces_a_stored_finding(self):
        launch = self.launch(properties=["overpotential"], ask_again=True, seed=7)
        self.launch(properties=["overpotential"], seed=7).work(RecordingOperation())
        # Stored since the run was planned.
        self.assertEqual(launch.work(RecordingOperation())["summary"]["failed"], 2)

    def test_cancelling_stops_after_the_finding_being_worked_on(self):
        operation = RecordingOperation(cancel_after=1)
        launch = self.launch(properties=["overpotential"])
        result = launch.work(operation)

        self.assertEqual(len(operation.progress_items), 1)
        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(result["message"], "Run cancelled.")
        self.assertEqual(result["summary"]["analysed"], 1)
        self.assertEqual(present(self.store.get_run(launch.fields["run_id"])).state, "cancelled")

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
        run_id = present(match).group(1)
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

    def test_ask_again_prints_the_seed_that_the_run_records(self):
        code, lines, _ = self.run_cli("--properties", "overpotential", "--ask-again")

        self.assertEqual(code, 0)
        [report] = (self.root / "runs").glob("*.json")
        seed = json.loads(report.read_text(encoding="utf-8"))["seed"]
        self.assertIsInstance(seed, int)
        self.assertTrue(lines[0].endswith(f"prompted/ocr, m, asking again with seed {seed}"))

    def test_ask_again_together_with_overwriting_findings_is_refused(self):
        for command, overwrite in (("run", "--overwrite"), ("pipeline", "--overwrite-findings")):
            stderr = io.StringIO()
            with (
                self.subTest(command),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit) as exit_,
            ):
                analyze_cli.build_parser().parse_args([command, "--ask-again", overwrite])
            self.assertEqual(exit_.exception.code, 2)
            self.assertIn("not allowed with argument", stderr.getvalue())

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

    def test_a_run_without_neo4j_prints_why_and_exits_1(self):
        with patch.object(self.prompt_sets, "latest", side_effect=ServiceUnavailable("Neo4j down")):
            code, lines, err = self.run_cli()

        self.assertEqual((code, lines), (1, []))
        self.assertEqual(err.splitlines()[-1], "Neo4j down")

    def test_neo4j_down_is_one_line_and_exits_1(self):
        for command in ("run", "pipeline", "benchmark"):
            stderr = io.StringIO()
            with (
                self.subTest(command),
                patch.object(analyze_cli, f"cmd_{command}", side_effect=ServiceUnavailable("down")),
                cli_workspace(
                    models=FakeModels(self.client),
                    ground_truth=GROUND_TRUTH,
                    prompt_sets=self.prompt_sets,
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                args = ["--extracted-root", str(self.root / "extracted")]
                self.assertEqual(analyze_cli.main([command, *args]), 1)
                self.assertEqual(stderr.getvalue().splitlines()[-1], "down")

    def recorded_numbers(self):
        [report] = (self.root / "runs").glob("*.json")
        return json.loads(report.read_text(encoding="utf-8"))["prompt_numbers"]

    def test_prompt_versions_choose_the_versions_of_the_run(self):
        older = {p.value: self.prompt_sets.latest(p).number for p in Property}
        for prop in Property:
            save_stricter(self.prompt_sets, prop)
        chosen = f"stability={older['stability']}, overpotential={older['overpotential']}"

        code, _, err = self.run_cli("--prompt-versions", chosen)

        self.assertEqual(code, 0, err)
        self.assertEqual(
            self.recorded_numbers(),
            older | {name: older[name] + 1 for name in ("activation_energy", "economic_viability")},
        )

    def test_a_prompt_set_version_that_cannot_be_used_exits_2(self):
        for chosen, message in (
            ("stability=99", "no version 99 of the stability Prompt Set"),
            ("overpotential=2", "prompt_numbers names overpotential"),
        ):
            with self.subTest(chosen):
                code, lines, err = self.run_cli(
                    "--properties", "stability", "--prompt-versions", chosen
                )
                self.assertEqual((code, lines), (2, []))
                self.assertIn(message, err)

    def test_repeated_prompt_versions_add_up(self):
        repeated = ["--prompt-versions", "stability=2", "--prompt-versions", "overpotential=3"]
        for command in ("run", "pipeline"):
            with self.subTest(command):
                args = analyze_cli.build_parser().parse_args([command, *repeated])
                self.assertEqual(args.prompt_versions, {"stability": 2, "overpotential": 3})
                args = analyze_cli.build_parser().parse_args([command])
                self.assertEqual(args.prompt_versions, {})

    def test_a_property_repeated_across_prompt_versions_is_refused(self):
        repeated = ["--prompt-versions", "stability=2", "--prompt-versions", "stability=3"]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_:
            analyze_cli.build_parser().parse_args(["run", *repeated])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("stability is given twice", stderr.getvalue())
        self.assertIn("stability=2,overpotential=3", stderr.getvalue().split("error:")[1])

    def test_malformed_prompt_versions_are_refused_with_an_example(self):
        for value in (
            "stability",
            "stability=",
            "stability=v2",
            "stability=0",
            "stability=²",
            "activity=2",
            "stability=2,stability=3",
            "stability=" + "9" * 5000,
        ):
            for command in ("run", "pipeline"):
                stderr = io.StringIO()
                with (
                    self.subTest(value, command=command),
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exit_,
                ):
                    analyze_cli.build_parser().parse_args([command, "--prompt-versions", value])
                self.assertEqual(exit_.exception.code, 2)
                self.assertIn("stability=2,overpotential=3", stderr.getvalue().split("error:")[1])

    def test_retrieval_without_an_embedding_model_exits_2(self):
        code, lines, err = self.run_cli("--method", "retrieval")

        self.assertEqual((code, lines), (2, []))
        self.assertIn("No embedding model configured", err)


if __name__ == "__main__":
    unittest.main()
