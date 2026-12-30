"""Keyword search with the Retrieval Method: chosen for an Analysis Run, a Prompt Trial and the
pipeline, over HTTP and in the CLI, and off unless asked for."""

import csv
import io
import json
import unittest
from typing import TYPE_CHECKING

from vocabulary import AnalysisMethod

from tests.fakes import markdown
from tests.test_chunk_version_choice import ChoiceFixture, CliFixture, RouteFixture
from tests.test_pipeline import A

PLAIN = "top_k=8;chunks=1200/150;embedding=fake-embed"
WITH_KEYWORDS = PLAIN + ";keyword_search=on;keyword_search_revision=1"


# Mixed into both the route and the CLI fixture; at run time it only adds to their setUp.
if TYPE_CHECKING:
    FixtureMixin = ChoiceFixture
else:
    FixtureMixin = object


class HiddenAnswer(FixtureMixin):
    """The answer is on the page farthest from the queries' vectors, in their exact terms, so the
    8 Chunks sent to the model hold it only with keyword search."""

    def setUp(self):
        super().setUp()
        pages = {n: "overpotential " * 20 for n in range(1, 10)}
        pages[10] = "cost cost cost: η = 310 mV, the η10 at 10 mA cm⁻²."
        (self.extracted / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown(pages), encoding="utf-8"
        )


class KeywordSearchRouteTest(HiddenAnswer, RouteFixture):
    def run_and_finding(self, run_id):
        body = self.http.get(f"/analysis/runs/{run_id}/findings").json()
        [finding] = body["findings"]
        return body["run"], finding

    def test_a_run_searches_by_keyword_only_when_asked_and_records_it(self):
        for request, on, settings in (
            ({}, False, PLAIN),
            ({"keyword_search": True}, True, WITH_KEYWORDS),
        ):
            with self.subTest(request):
                run, finding = self.run_and_finding(self.start_run(**request))
                self.assertEqual((run["keyword_search"], run["settings"]), (on, settings))
                self.assertEqual((finding["reported"], finding["settings"]), (on, settings))

    def test_results_with_and_without_it_are_never_reused_for_each_other(self):
        def statuses(**request):
            run, finding = self.run_and_finding(self.start_run(**request))
            [status] = [name for name in ("analysed", "reused") if run["summary"][name]]
            return status, finding["reported"]

        self.assertEqual(statuses(), ("analysed", False))
        self.assertEqual(statuses(keyword_search=True), ("analysed", True))
        self.assertEqual(statuses(), ("reused", False))
        self.assertEqual(statuses(keyword_search=True), ("reused", True))

    def test_a_benchmark_and_the_reporting_matrix_keep_them_apart(self):
        ids = [self.start_run(), self.start_run(keyword_search=True)]
        latest = self.http.post("/benchmark?format=csv", json={})
        rows = {
            (row["run_id"], row["settings"]) for row in csv.DictReader(io.StringIO(latest.text))
        }
        self.assertEqual(rows, {(ids[0], PLAIN), (ids[1], WITH_KEYWORDS)})

        def columns(run_ids):
            matrix = self.http.post("/corpus/export?format=matrix.csv", json={"run_ids": run_ids})
            return [c for c in matrix.text.splitlines()[0].split(",") if "retrieval" in c]

        self.assertEqual(
            columns(ids),
            ["overpotential:retrieval:ocr", "overpotential:retrieval:ocr:keyword-search"],
        )
        self.assertEqual(columns(ids[1:]), ["overpotential:retrieval:ocr"])

    def test_the_prompted_method_ignores_it(self):
        run, _ = self.run_and_finding(self.start_run(method="prompted", keyword_search=True))
        self.assertIs(run["keyword_search"], False)
        self.assertNotIn("keyword", run["settings"])

    def test_a_trial_searches_by_keyword_only_when_asked(self):
        body = {"doi": A, "property": "overpotential", "method": "retrieval"}
        for request, on in ((body, False), (body | {"keyword_search": True}, True)):
            with self.subTest(on):
                response = self.http.post("/analysis/trial", json=request)
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(
                    (result["keyword_search"], result["finding"]["reported"]), (on, on)
                )
        prompted = self.http.post(
            "/analysis/trial", json=body | {"method": "prompted", "keyword_search": True}
        )
        self.assertIs(prompted.json()["keyword_search"], False)

    def test_the_pipeline_passes_it_to_its_retrieval_run_only(self):
        body = {"dois": [A], "properties": ["overpotential"], "keyword_search": True}
        response = self.http.post("/pipeline", json=body)
        self.assertEqual(response.status_code, 202, response.text)
        self.finish("/pipeline/status")
        self.assertEqual(
            {run.method: run.keyword_search for run in self.store.list_runs()},
            {AnalysisMethod.PROMPTED: False, AnalysisMethod.RETRIEVAL: True},
        )


class KeywordSearchCliTest(HiddenAnswer, CliFixture):
    def test_run_and_pipeline_record_it_only_with_the_flag(self):
        for command in ("run", "pipeline"):
            for flag, on in (((), False), (("--keyword-search",), True)):
                with self.subTest(command=command, on=on):
                    self.store.runs.clear()
                    code, _, err = self.run_cli(command, *self.commands()[command], *flag)
                    self.assertEqual(code, 0, err)
                    [run] = [
                        run
                        for run in self.store.list_runs()
                        if run.method is AnalysisMethod.RETRIEVAL
                    ]
                    self.assertIs(run.keyword_search, on)

    def test_a_trial_searches_by_keyword_only_with_the_flag(self):
        for flag, on in (((), False), (("--keyword-search",), True)):
            with self.subTest(on):
                code, out, err = self.run_cli("trial", *self.commands()["trial"], *flag, "--json")
                self.assertEqual(code, 0, err)
                self.assertIs(json.loads(out)["finding"]["reported"], on)


if __name__ == "__main__":
    unittest.main()
