import contextlib
import io
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from analysis import InMemoryAnalysisStore
from corpus import FigureReading, FigureValue
from fastapi.testclient import TestClient
from ground_truth import parse_ground_truth_rows
from indexing import InMemoryChunkStore
from pipeline import PipelineEvents, PipelineRequest
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import MemoryStorage, Workspace

import analyze_cli
import main
from tests.fakes import (
    CHUNK_VERSIONS,
    OCR_PARAMETERS,
    FakeChatClient,
    FakeModels,
    cli_workspace,
    config_prompt_sets,
    last_passage,
)
from tests.paths import REPO_ROOT
from tests.test_analysis_run_service import save_stricter
from tests.test_retrieval import FakeEmbedder, answer_from_passage
from tests.typed import present

A, B, NO_PDF = "10.1039/d3mh02090h", "10.1002/adfm.202204086", "10.1000/no-pdf"

GROUND_TRUTH = parse_ground_truth_rows(
    [
        ("doi", "Material", "Overpotential (mV)", "Stability test (h)"),
        (A, "S-FeCo", 310, 275),
        (B, "Ce-NiFe", 195, None),
        (NO_PDF, "X", 1, None),
    ]
)

OCR_TEXT = {
    "10.1039_D3MH02090H.pdf": ["Intro.", "The overpotential of S-FeCo is η = 310 mV."],
    "10.1002_adfm.202204086.pdf": ["Nothing about it."],
}

PROPERTIES = [Property.OVERPOTENTIAL, Property.STABILITY]
FIGURE_PAGE = 'The overpotential is low.\n\n<img src="images/bbox_1_1_9_9.jpg" />'


def answer_from_figure_page(messages, _):
    """Quotes the text of `FIGURE_PAGE`, and the value only its figure holds when it is there."""
    quotes = {"The overpotential is low": 20, "Pt: 31": 31}
    values = [
        {"evidence": quote, "quantity": "overpotential_mV", "value": value, "unit": "mV"}
        for quote, value in quotes.items()
        if quote in last_passage(messages) and "overpotential_mV" in messages[0]["content"]
    ]
    return {"reported": bool(values), "values": values}


class FakeOcr:
    def __init__(self, down=False):
        self.down = down
        self.calls = 0

    def with_overrides(self, temperature=None, max_tokens=None, request_timeout=None):
        return self

    def model_parameters(self):
        return {"model": "fake-ocr", **OCR_PARAMETERS}

    def ocr_document(self, file_name, content_type, data, mode):
        self.calls += 1
        if self.down:
            raise ConnectionError("Connection refused")
        texts = OCR_TEXT[file_name]
        return SimpleNamespace(
            pages=[SimpleNamespace(page_number=i, text=t) for i, t in enumerate(texts, start=1)],
            page_count=len(texts),
            model="fake-ocr",
        )


def one_value(*_):
    return FigureReading("", [FigureValue("Pt", "31")])


@contextlib.contextmanager
def pages_with_a_figure(read_figure=one_value):
    """Every PDF is one page with one figure, which the OCR model reads with `read_figure`."""
    with (
        patch.dict(OCR_TEXT, {name: [FIGURE_PAGE] for name in OCR_TEXT}),
        patch.object(FakeOcr, "crop_figures", lambda *_: [b"png"], create=True),
        patch.object(FakeOcr, "read_figure", read_figure, create=True),
    ):
        yield


class PipelineFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "data"
        self.source.mkdir()
        for name in OCR_TEXT:
            (self.source / name).write_bytes(b"%PDF-1.4 fake")
        (self.source / "notes.pdf").write_bytes(b"not a corpus file")
        self.extracted = self.root / "extracted"
        self.prompt_sets = config_prompt_sets()
        self.ocr = FakeOcr()
        self.client = FakeChatClient(answer_from_passage)
        self.store = InMemoryAnalysisStore()
        self.chunks = InMemoryChunkStore()
        self.embedder = FakeEmbedder()

    def workspace(self):
        return workspace(self)

    def service(self, ground_truth=GROUND_TRUTH):
        """The Pipeline, with its stages supplied by the fixture's Workspace."""
        return workspace(self, ground_truth).pipeline()


def workspace(fixture, ground_truth=GROUND_TRUTH):
    """The fixture's folders, models and stores as a Workspace."""
    return Workspace(
        source_root=fixture.source,
        extracted_root=fixture.extracted,
        prompt_sets=fixture.prompt_sets,
        ground_truth=ground_truth,
        doi_overrides={},
        chunk_versions=CHUNK_VERSIONS,
        models=FakeModels(fixture.client, embedder=fixture.embedder, ocr=fixture.ocr),
        storage=MemoryStorage(fixture.store, fixture.chunks),
    )


def stages(report):
    return {stage.name: stage for stage in report.stages}


class PipelineServiceTest(PipelineFixture):
    def test_full_pipeline(self):
        seen = []
        report = self.service().run(
            PipelineRequest(properties=PROPERTIES), PipelineEvents(on_stage=seen.append)
        )
        self.assertEqual(report.state, "completed", report.model_dump_json(indent=2))
        self.assertEqual(report.dois, [A, B])
        self.assertEqual(report.missing_pdfs, [NO_PDF])
        self.assertEqual(
            [s.name for s in seen], ["extraction", "indexing", "analysis", "benchmark"]
        )
        self.assertTrue((self.extracted / "ocr" / "plain" / "10.1039_D3MH02090H.md").exists())
        self.assertEqual(stages(report)["extraction"].details["summary"]["written"], 2)
        self.assertEqual(stages(report)["indexing"].details["ocr"]["summary"]["indexed"], 2)
        self.assertEqual(len(report.run_ids), 2)
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual(
            {(r.method, r.state) for r in runs},
            {(AnalysisMethod.PROMPTED, "completed"), (AnalysisMethod.RETRIEVAL, "completed")},
        )
        rows = {(r.method, r.property): r for r in report.benchmark.rows}
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[("retrieval", Property.OVERPOTENTIAL)].values_matched, 1)

    def test_chat_parameter_overrides_reach_every_run(self):
        report = self.service().run(
            PipelineRequest(properties=PROPERTIES, temperature=0.7, max_tokens=512)
        )
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual(len(runs), 2)
        self.assertEqual({(r.temperature, r.max_tokens) for r in runs}, {(0.7, 512)})

    def test_without_overrides_every_run_uses_the_registry_parameters(self):
        report = self.service().run(PipelineRequest(properties=PROPERTIES))
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual(
            {(r.temperature, r.max_tokens, r.top_p, r.reasoning_effort) for r in runs},
            {(0.0, 2048, None, None)},
        )

    def test_top_p_and_reasoning_effort_overrides_reach_every_run(self):
        report = self.service().run(
            PipelineRequest(properties=PROPERTIES, top_p=0.9, reasoning_effort="high")
        )
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual(
            {(r.temperature, r.top_p, r.reasoning_effort) for r in runs}, {(0.0, 0.9, "high")}
        )

    def test_chosen_prompt_set_versions_reach_every_run(self):
        older = self.prompt_sets.latest(Property.STABILITY).number
        newer = save_stricter(self.prompt_sets, Property.STABILITY).number
        for numbers, expected in (({"stability": older}, older), ({}, newer)):
            with self.subTest(numbers):
                report = self.service().run(
                    PipelineRequest(
                        properties=PROPERTIES,
                        prompt_numbers=numbers,  # ty: ignore[invalid-argument-type]  # strings, as JSON has them
                    )
                )
                runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
                self.assertEqual(
                    [r.prompt_numbers[Property.STABILITY] for r in runs], [expected] * 2
                )

    def test_a_null_temperature_is_an_override_to_not_sent(self):
        # Missing is no override; present as null is "not sent", as for a run.
        request = PipelineRequest.model_validate({"properties": PROPERTIES, "temperature": None})
        report = self.service().run(request)
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual({r.temperature for r in runs}, {None})

    def test_figures_are_read_only_for_ocr_figures(self):
        for rendition, folder, expected in (
            ("ocr", "plain", False),
            ("ocr_figures", "figures", True),
        ):
            with self.subTest(rendition), pages_with_a_figure():
                report = self.service().run(
                    PipelineRequest(
                        properties=PROPERTIES,
                        methods=["prompted"],
                        overwrite_extraction=True,
                        renditions=[rendition],
                    )
                )
                text = (self.extracted / "ocr" / folder / "10.1039_D3MH02090H.md").read_text(
                    "utf-8"
                )
                self.assertEqual("- Pt: 31" in text, expected)
                self.assertEqual(
                    "2 values from 2 figures" in stages(report)["extraction"].message, expected
                )
                run = present(self.store.get_run(report.run_ids[0]))
                self.assertEqual(run.figure_documents, 2 if expected else 0)

    def test_ocr_with_and_without_figures_side_by_side(self):
        self.client = FakeChatClient(answer_from_figure_page)
        with pages_with_a_figure():
            report = self.service().run(
                PipelineRequest(properties=PROPERTIES, renditions=["ocr", "ocr_figures"])
            )
        self.assertEqual(report.state, "completed", report.model_dump_json(indent=2))
        self.assertEqual(self.ocr.calls, 2)  # once per Document, not per Rendition
        indexing = stages(report)["indexing"].details
        self.assertEqual(
            {name: details["summary"]["indexed"] for name, details in indexing.items()},
            {"ocr": 2, "ocr_figures": 2},
        )
        both = {(m, r) for m in ("prompted", "retrieval") for r in ("ocr", "ocr_figures")}
        self.assertEqual({(r.method, r.rendition) for r in report.benchmark.rows}, both)
        runs = [present(self.store.get_run(run_id)) for run_id in report.run_ids]
        self.assertEqual({(r.method.value, r.rendition.value) for r in runs}, both)
        for run in runs:
            with self.subTest(method=run.method.value, rendition=run.rendition.value):
                with_figures = run.rendition is Rendition.OCR_FIGURES
                self.assertEqual(run.figure_documents, 2 if with_figures else 0)
                evidence = [
                    value.evidence
                    for finding in self.store.run_findings(run.id)
                    for value in finding.values
                ]
                expected = [("The overpotential is low", True, False)]
                if with_figures:
                    expected.append(("Pt: 31", True, True))
                self.assertCountEqual(
                    [(e.quote, e.verified, e.from_figure) for e in evidence], expected * 2
                )

    def test_an_ocr_server_lost_while_reading_figures_says_how_to_fix(self):
        def unreachable(*_):
            raise ConnectionError("Connection refused")

        with pages_with_a_figure(unreachable):
            report = self.service().run(
                PipelineRequest(
                    properties=PROPERTIES, methods=["prompted"], renditions=["ocr_figures"]
                )
            )
        extraction = stages(report)["extraction"]
        self.assertEqual(extraction.details["summary"]["written"], 2)  # the ocr texts
        self.assertEqual({o["method"] for o in extraction.details["failed"]}, {"ocr_figures"})
        self.assertIn("docker compose --profile ocr", extraction.message)

    def test_second_run_reuses_everything(self):
        self.service().run(PipelineRequest(properties=PROPERTIES))
        calls, ocr_calls = len(self.client.calls), self.ocr.calls
        report = self.service().run(PipelineRequest(properties=PROPERTIES))
        self.assertEqual(report.state, "completed")
        self.assertEqual(stages(report)["extraction"].details["summary"]["skipped"], 2)
        self.assertEqual(stages(report)["indexing"].details["ocr"]["summary"]["skipped"], 2)
        for run_id in report.run_ids:
            self.assertEqual(present(self.store.get_run(run_id)).summary()["reused"], 4)
        self.assertEqual((len(self.client.calls), self.ocr.calls), (calls, ocr_calls))

    def test_prompted_only_skips_indexing(self):
        report = self.service().run(
            PipelineRequest(methods=[AnalysisMethod.PROMPTED], properties=PROPERTIES, dois=[A])
        )
        self.assertEqual(report.state, "completed")
        self.assertEqual(report.dois, [A])
        self.assertEqual(stages(report)["indexing"].state, "skipped")
        self.assertEqual(self.embedder.documents, 0)

    def test_ocr_down_is_partial_and_says_how_to_fix(self):
        self.ocr.down = True
        report = self.service().run(PipelineRequest(properties=PROPERTIES))
        self.assertEqual(report.state, "partial")
        extraction = stages(report)["extraction"]
        self.assertEqual(extraction.state, "partial")
        self.assertIn("docker compose --profile ocr", extraction.message)
        self.assertEqual(self.ocr.calls, 1)  # the rest are skipped after the first failure
        self.assertEqual(stages(report)["analysis"].state, "partial")
        self.assertEqual(stages(report)["benchmark"].state, "skipped")
        self.assertEqual(report.run_ids, [])

    def test_without_ground_truth_uses_all_pdfs_and_skips_benchmark(self):
        report = self.service(ground_truth=None).run(
            PipelineRequest(methods=[AnalysisMethod.PROMPTED], properties=PROPERTIES)
        )
        self.assertEqual(sorted(report.dois), sorted([A, B]))
        self.assertEqual(stages(report)["benchmark"].state, "skipped")

    def test_runs_without_ground_truth_documents_skip_benchmark(self):
        ground_truth = parse_ground_truth_rows(
            [("doi", "Material", "Overpotential (mV)"), (NO_PDF, "X", 1)]
        )
        report = self.service(ground_truth=ground_truth).run(
            PipelineRequest(methods=[AnalysisMethod.PROMPTED], properties=PROPERTIES, dois=[A])
        )
        self.assertEqual(report.state, "completed", report.model_dump_json(indent=2))
        benchmark = stages(report)["benchmark"]
        self.assertEqual(benchmark.state, "skipped")
        self.assertEqual(benchmark.message, "No Ground Truth Documents in scope.")
        self.assertIsNone(report.benchmark)

    def test_no_documents_fails_at_scope(self):
        report = self.service().run(PipelineRequest(dois=[NO_PDF]))
        self.assertEqual(report.state, "failed")
        self.assertEqual(report.stages[-1].name, "scope")

    def test_cancel_stops_between_stages(self):
        checks = iter([False, False, True])
        report = self.service().run(
            PipelineRequest(properties=PROPERTIES), should_stop=lambda: next(checks, True)
        )
        self.assertEqual(report.state, "cancelled")
        self.assertNotIn("analysis", stages(report))


class PipelineRouteTest(PipelineFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        main.app.state.workspace = self.workspace
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def wait_until_done(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.http.get("/pipeline/status").json()
            if status["state"] != "running":
                return status
            time.sleep(0.02)
        self.fail("pipeline did not finish")

    def test_start_and_finish(self):
        with self.http:
            response = self.http.post(
                "/pipeline", json={"properties": ["overpotential"], "methods": ["prompted"]}
            )
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(response.json()["missing_pdfs"], [NO_PDF])
            status = self.wait_until_done()
        self.assertEqual(status["state"], "completed", status)
        self.assertEqual(len(status["run_ids"]), 1)
        self.assertEqual(
            [s["name"] for s in status["stages"]],
            ["extraction", "indexing", "analysis", "benchmark"],
        )
        self.assertEqual(len(status["benchmark"]["rows"]), 1)

    def test_sampling_overrides_null_and_missing_reach_every_run(self):
        names = ("seed", "presence_penalty", "top_k")
        registry = {"seed": 7, "presence_penalty": 1.5, "top_k": 40}
        for overrides, expected in (
            ({"seed": 0, "presence_penalty": 0.0, "top_k": 20}, (0, 0.0, 20)),
            (dict.fromkeys(names), (None, None, None)),
            ({}, (7, 1.5, 40)),
            ({"seed": 1, "top_k": None}, (1, 1.5, None)),
        ):
            with (
                self.subTest(overrides=overrides),
                patch.dict("tests.fakes.CHAT_PARAMETERS", registry),
                self.http,
            ):
                response = self.http.post(
                    "/pipeline", json={"properties": ["overpotential"], **overrides}
                )
                self.assertEqual(response.status_code, 202, response.text)
                status = self.wait_until_done()
                runs = [present(self.store.get_run(run_id)) for run_id in status["run_ids"]]
                self.assertEqual(
                    [(r.seed, r.presence_penalty, r.top_k) for r in runs], [expected] * 2
                )

    def test_out_of_range_sampling_overrides_are_refused(self):
        for overrides in ({"seed": -1}, {"presence_penalty": 2.1}, {"top_k": 0}):
            with self.subTest(overrides=overrides):
                response = self.http.post("/pipeline", json=overrides)
                self.assertEqual(response.status_code, 422, response.text)

    def test_ask_again_picks_a_seed_and_refuses_a_used_one_and_contradictions(self):
        request = {"properties": ["overpotential"], "methods": ["prompted"], "ask_again": True}
        with self.http:
            response = self.http.post("/pipeline", json=request)
            self.assertEqual(response.status_code, 202, response.text)
            seed = response.json()["seed"]
            [run_id] = self.wait_until_done()["run_ids"]
            self.assertEqual(present(self.store.get_run(run_id)).seed, seed)
            for path, body in (
                ("/pipeline", request),
                ("/analysis/runs", {"properties": ["overpotential"], "ask_again": True}),
            ):
                with self.subTest(path):
                    used = self.http.post(path, json={**body, "seed": seed})
                    self.assertEqual(used.status_code, 400, used.text)
                    self.assertIn(f"seed {seed} ", used.json()["detail"])
            for path, overwrite in (
                ("/pipeline", "overwrite_findings"),
                ("/analysis/runs", "overwrite"),
            ):
                with self.subTest(overwrite):
                    both = self.http.post(path, json={"ask_again": True, overwrite: True})
                    self.assertEqual(both.status_code, 422, both.text)

    def affected(self, **request):
        body = {"properties": ["overpotential"], "overwrite_findings": True, **request}
        response = self.http.post("/pipeline/affected-runs", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["count"], len(response.json()["run_ids"]))
        return set(response.json()["run_ids"])

    def pipeline_runs(self, **request):
        """The ids of a finished pipeline's runs, by Analysis Method."""
        request = PipelineRequest.model_validate({"properties": ["overpotential"], **request})
        runs = [present(self.store.get_run(i)) for i in self.service().run(request).run_ids]
        return {run.method.value: run.id for run in runs}

    def test_affected_runs_are_those_whose_findings_overwriting_would_replace(self):
        self.assertEqual(self.affected(), set())
        first = self.pipeline_runs()
        second = self.pipeline_runs(methods=["prompted"], dois=[B])  # reuses one of them
        self.pipeline_runs(seed=7)
        self.pipeline_runs(properties=["stability"])
        calls, runs = len(self.client.calls), len(self.store.list_runs())

        self.assertEqual(self.affected(), {*first.values(), *second.values()})
        self.assertEqual(self.affected(methods=["retrieval"]), {first["retrieval"]})
        self.assertEqual(self.affected(methods=["prompted"], dois=[A]), {first["prompted"]})
        self.assertEqual(self.affected(temperature=0.5), set())
        self.assertEqual((len(self.client.calls), len(self.store.list_runs())), (calls, runs))

        # Findings from a Rendition that is gone: extracting it may give the same text again.
        shutil.rmtree(self.extracted)
        self.assertEqual(
            self.affected(methods=["prompted"]), {first["prompted"], second["prompted"]}
        )

    def test_affected_runs_follow_the_text_each_method_will_use(self):
        old = self.pipeline_runs()
        with patch.dict(OCR_TEXT, {name: ["Another text."] for name in OCR_TEXT}):
            new = self.pipeline_runs(methods=["prompted"], overwrite_extraction=True)
        # The new text has no Retrieval Findings yet, and its Chunks are still the old ones.
        self.assertEqual(self.affected(), {new["prompted"], old["retrieval"]})
        # A new extraction can give any text again.
        self.assertEqual(
            self.affected(methods=["prompted"], overwrite_extraction=True),
            {old["prompted"], new["prompted"]},
        )
        # It changes nothing for the Retrieval Method while its Chunks are not cut again.
        with patch.dict(OCR_TEXT, {name: ["Another text."] for name in OCR_TEXT}):
            latest = self.pipeline_runs(methods=["retrieval"], overwrite_index=True)
        self.assertEqual(
            self.affected(methods=["retrieval"], overwrite_extraction=True), {latest["retrieval"]}
        )
        # Cutting them again gives the first text, or leaves the latest one when it fails.
        self.pipeline_runs(methods=["prompted"], overwrite_extraction=True)
        self.assertEqual(
            self.affected(methods=["retrieval"], overwrite_index=True),
            {old["retrieval"], latest["retrieval"]},
        )

    def test_affected_runs_count_those_changed_when_indexing_again_fails(self):
        """The old Chunks then stay, and so does the text that is asked about."""
        old = self.pipeline_runs(methods=["retrieval"])
        with patch.dict(OCR_TEXT, {name: ["Another text."] for name in OCR_TEXT}):
            self.pipeline_runs(methods=["prompted"], overwrite_extraction=True)
        before = [f.created_at for f in self.store.run_findings(old["retrieval"])]
        named = self.affected(methods=["retrieval"], overwrite_index=True)

        with (
            patch.object(
                self.embedder, "embed_documents", side_effect=ConnectionError("down"), create=True
            ),
            patch("analysis.runs.utc_now", lambda: "later"),
        ):
            self.pipeline_runs(methods=["retrieval"], overwrite_index=True, overwrite_findings=True)

        after = [f.created_at for f in self.store.run_findings(old["retrieval"])]
        self.assertNotEqual(after, before)
        self.assertEqual(named, {old["retrieval"]})

    def test_affected_runs_refuses_what_the_pipeline_would_refuse(self):
        for body, status in (
            ({"dois": [NO_PDF]}, 400),
            ({"prompt_numbers": {"stability": 99}}, 404),
            ({"temperature": 9}, 422),
        ):
            with self.subTest(body):
                response = self.http.post("/pipeline/affected-runs", json=body)
                self.assertEqual(response.status_code, status, response.text)

    def test_conflicts_and_bad_scope(self):
        main.app.state.operations.status("analysis")["state"] = "running"
        self.assertEqual(self.http.post("/pipeline", json={}).status_code, 409)
        main.app.state.operations.status("analysis")["state"] = "idle"
        main.app.state.operations.status("pipeline")["state"] = "running"
        self.assertEqual(self.http.post("/analysis/runs", json={}).status_code, 409)
        self.assertEqual(self.http.post("/pipeline/cancel").status_code, 200)
        main.app.state.operations.status("pipeline")["state"] = "idle"
        self.assertEqual(self.http.post("/pipeline/cancel").status_code, 409)
        self.assertEqual(self.http.post("/pipeline", json={"dois": [NO_PDF]}).status_code, 400)


class PipelineCliTest(PipelineFixture):
    def test_writes_report_and_csvs(self):
        out = self.root / "out"
        with (
            cli_workspace(
                source_root=self.source,
                extracted_root=self.extracted,
                prompt_sets=self.prompt_sets,
                ground_truth=GROUND_TRUTH,
                models=FakeModels(self.client, embedder=self.embedder, ocr=self.ocr),
                storage=MemoryStorage(self.store, self.chunks),
            ),
            patch("builtins.print"),
        ):
            code = analyze_cli.main(
                [
                    "pipeline",
                    "--methods",
                    "prompted",
                    "--properties",
                    "overpotential",
                    "--out",
                    str(out),
                    "--no-store",
                ]
            )
        names = sorted(p.name for p in out.iterdir())
        self.assertEqual(code, 0, names)
        self.assertEqual(sum(n.startswith("run_") for n in names), 1)
        self.assertTrue(any(n.endswith("_benchmark.csv") for n in names))
        self.assertTrue(any(n.endswith("_documents.csv") for n in names))
        self.assertTrue(any(n.endswith(".json") for n in names))

    def test_no_figures_is_an_unknown_argument(self):
        stderr = io.StringIO()
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_,
        ):
            analyze_cli.main(["pipeline", "--no-figures"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("unrecognized arguments: --no-figures", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
