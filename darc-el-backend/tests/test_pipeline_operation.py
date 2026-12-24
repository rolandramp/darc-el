"""The Pipeline's Background Operation, started without HTTP and run with a recording fake,
and `analyze pipeline`, which runs the same operation."""

import contextlib
import csv
import io
import re
import unittest

import pipeline
from analysis import PromptSetNotFound
from infra.errors import NotConfigured
from vocabulary import Property
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import FakeModels, RecordingOperation, cli_workspace
from tests.test_analysis_run_service import save_stricter
from tests.test_pipeline import GROUND_TRUTH, NO_PDF, PROPERTIES, A, B, PipelineFixture, workspace

STAGES = ["extraction", "indexing", "analysis", "benchmark"]


class CancelAfterStages(RecordingOperation):
    """Asks to cancel once `count` stage reports are in the status."""

    def __init__(self, count):
        super().__init__()
        self.count = count

    def cancelled(self):
        return len(self.fields.get("stages", [])) >= self.count


class PipelineOperationTest(PipelineFixture):
    def launch(self, ground_truth=GROUND_TRUTH, **request):
        request.setdefault("properties", PROPERTIES)
        return pipeline.start(pipeline.PipelineRequest(**request))(workspace(self, ground_truth))

    def test_setup_finds_the_documents_and_describes_the_launch(self):
        launch = self.launch()

        pipeline_id = launch.fields["pipeline_id"]
        self.assertEqual(launch.message, "Pipeline started.")
        self.assertEqual(
            launch.fields,
            {
                "pipeline_id": pipeline_id,
                "started_at": launch.fields["started_at"],
                "stage": "extraction",
                "done": 0,
                "total": None,
                "stages": [],
                "run_ids": [],
                "scope": "ground_truth",
            },
        )
        self.assertEqual(
            launch.reply,
            {
                "status": "started",
                "pipeline_id": pipeline_id,
                "dois": [A, B],
                "missing_pdfs": [NO_PDF],
            },
        )
        self.assertEqual(self.store.list_runs(), [])

    def test_work_runs_every_stage_in_order_and_reports_progress(self):
        operation = RecordingOperation()
        result = self.launch().work(operation)

        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["message"], "Pipeline completed.")
        self.assertEqual(len(result["benchmark"]["rows"]), 4)
        self.assertNotIn("documents", result["benchmark"])
        self.assertEqual([s["name"] for s in operation.fields["stages"]], STAGES)
        self.assertEqual(len(operation.fields["run_ids"]), 2)
        self.assertEqual({r.id for r in self.store.list_runs()}, set(operation.fields["run_ids"]))
        progress = [
            (u["stage"], u["current"], u["done"], u["total"])
            for u in operation.updates
            if "done" in u and "stage" in u
        ]
        self.assertEqual(progress[0], ("extraction", "ocr:10.1039_D3MH02090H.pdf", 1, 2))
        self.assertIn(("indexing", A, 1, 2), progress)
        self.assertIn(("analysis", "prompted/ocr", 0, 4), progress)
        self.assertIn(("analysis", f"prompted:{A}:overpotential", 1, 4), progress)
        self.assertIsNone(operation.fields["current"])

    def test_work_announces_items_stages_and_runs_for_whoever_watches(self):
        operation = RecordingOperation()
        self.launch(methods=["prompted"], properties=["overpotential"]).work(operation)

        kinds = [a["kind"] for a in operation.announcements]
        self.assertEqual(
            kinds,
            [
                "extraction",
                "extraction",
                "stage",
                "stage",
                "run",
                "analysis",
                "analysis",
                "stage",
                "stage",
            ],
        )
        run = operation.announcements[4]
        self.assertEqual(
            (run["method"], run["rendition"], run["documents"], run["properties"]),
            ("prompted", "ocr", 2, 1),
        )
        finding = operation.announcements[5]
        self.assertEqual((finding["done"], finding["total"]), (1, 2))
        self.assertEqual(finding["outcome"]["doi"], A)

    def test_cancelling_stops_between_stages_and_keeps_finished_work(self):
        operation = CancelAfterStages(2)
        result = self.launch().work(operation)

        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(result["message"], "Pipeline cancelled.")
        self.assertIsNone(result["benchmark"])
        self.assertEqual([s["name"] for s in operation.fields["stages"]], STAGES[:2])
        self.assertEqual(self.store.list_runs(), [])
        self.assertTrue((self.extracted / "ocr" / "plain" / "10.1039_D3MH02090H.md").exists())

    def test_without_ground_truth_every_pdf_is_in_scope(self):
        launch = self.launch(ground_truth=None, methods=["prompted"])
        self.assertEqual(launch.fields["scope"], "corpus")
        self.assertEqual(sorted(launch.reply["dois"]), sorted([A, B]))

    def test_nothing_to_analyse_is_refused_before_anything_runs(self):
        with self.assertRaisesRegex(ValueError, "none of the requested Documents has a PDF"):
            self.launch(dois=[NO_PDF])

    def test_a_chosen_prompt_set_version_that_cannot_be_used_is_refused_before_anything_runs(self):
        for numbers, error, message in (
            ({"stability": 99}, PromptSetNotFound, "no version 99 of the stability"),
            ({"economic_viability": 2}, ValueError, "names economic_viability"),
        ):
            with self.subTest(numbers), self.assertRaisesRegex(error, message):
                self.launch(prompt_numbers=numbers)

    def test_retrieval_without_an_embedding_model_is_refused(self):
        self.embedder = None
        with self.assertRaises(NotConfigured):
            self.launch()


CLI_OUTPUT = """\
  [1/2] written ocr:10.1039_D3MH02090H.pdf
  [2/2] written ocr:10.1002_adfm.202204086.pdf
== extraction: completed. 2 written, 0 already there, 0 failed.
  [1/2] indexed 10.1039/d3mh02090h 2 chunks
  [2/2] indexed 10.1002/adfm.202204086 1 chunks
== indexing: completed. ocr: 2 indexed, 0 already there, 0 failed
-- run <id>: prompted/ocr, 2 Documents x 1 Properties
  [1/2] analysed 10.1039/d3mh02090h overpotential
  [2/2] analysed 10.1002/adfm.202204086 overpotential
-- run <id>: retrieval/ocr, 2 Documents x 1 Properties
  [1/2] analysed 10.1039/d3mh02090h overpotential
  [2/2] analysed 10.1002/adfm.202204086 overpotential
== analysis: completed. prompted/ocr: 2 analysed, 0 reused, 0 failed; \
retrieval/ocr: 2 analysed, 0 reused, 0 failed
== benchmark: completed. 2 run x Property rows scored.
"""


class PipelineCliOutputTest(PipelineFixture):
    def run_cli(self, *args):
        out = io.StringIO()
        with (
            cli_workspace(
                source_root=self.source,
                extracted_root=self.extracted,
                prompt_sets=self.prompt_sets,
                ground_truth=GROUND_TRUTH,
                models=FakeModels(self.client, embedder=self.embedder, ocr=self.ocr),
                storage=MemoryStorage(self.store, self.chunks),
            ),
            contextlib.redirect_stdout(out),
        ):
            code = analyze_cli.main(
                ["pipeline", "--out", str(self.root / "out"), "--no-store", *args]
            )
        return code, re.sub(r"run [0-9a-f]{12}:", "run <id>:", out.getvalue())

    def test_prints_each_item_stage_and_run_then_the_benchmark(self):
        code, output = self.run_cli("--properties", "overpotential")

        self.assertEqual(code, 0, output)
        self.assertTrue(output.startswith(CLI_OUTPUT), output)
        rest = output[len(CLI_OUTPUT) :]
        self.assertRegex(rest, r"^\nmethod/rendition/model T max p effort +property")
        self.assertRegex(
            rest,
            r"\nprompted/ocr/m T=0\.0 max=2048 p=– effort=– +overpotential +v\d+\+[0-9a-f]{12} +2    0  1\.00",
        )
        self.assertIn("\n\nNo PDF for: 10.1000/no-pdf\n", rest)
        self.assertRegex(
            rest, r"\n\npipeline [0-9a-f]{12}: completed\. Report: .*pipeline_[0-9a-f]{12}\.json\n$"
        )

    def test_prompt_versions_choose_the_versions_of_every_run(self):
        older = self.prompt_sets.latest(Property.STABILITY)
        save_stricter(self.prompt_sets, Property.STABILITY)

        code, output = self.run_cli(
            "--properties", "stability", "--prompt-versions", f"stability={older.number}"
        )

        self.assertEqual(code, 0, output)
        used = [
            row["prompt_version"]
            for path in (self.root / "out").glob("run_*.csv")
            for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))
        ]
        self.assertEqual(used, [older.tag] * 4)

    def test_an_unknown_prompt_set_version_exits_2_before_anything_runs(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code, output = self.run_cli("--prompt-versions", "stability=99")
        self.assertEqual((code, output), (2, ""))
        self.assertIn("no version 99 of the stability Prompt Set", stderr.getvalue())
        self.assertEqual(self.ocr.calls, 0)

    def test_an_item_shows_its_time_from_one_second_up(self):
        for duration, suffix in ((None, ""), (0.0, ""), (0.001, ""), (0.4, ""), (12.3, " (12s)")):
            with self.subTest(duration=duration):
                outcome = {"status": "written", "method": "ocr", "source": "a.pdf"}
                line = analyze_cli.describe_pipeline_event(
                    {
                        "kind": "extraction",
                        "done": 1,
                        "total": 1,
                        "outcome": {**outcome, "duration_s": duration},
                    }
                )
                self.assertEqual(line, "  [1/1] written ocr:a.pdf" + suffix)


if __name__ == "__main__":
    unittest.main()
