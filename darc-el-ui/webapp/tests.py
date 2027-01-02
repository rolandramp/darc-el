import json
import os
import re
import runpy
import tempfile
import threading
from contextlib import redirect_stderr
from html import unescape
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import quote

import httpx
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.http import HttpResponseBadRequest, QueryDict
from django.test import Client, SimpleTestCase, override_settings
from django.urls import reverse
from django.utils.html import strip_tags
from django.utils.log import configure_logging

from webapp import analysis_views, document_views, health

RUN = {
    "id": "run1",
    "method": "prompted",
    "rendition": "ocr",
    "model": "ministral",
    "settings": "pages;back_matter_cut",
    "group": "g",
    "state": "completed",
    "message": "8 analysed.",
    "started_at": "2026-12-08T10:00:00+00:00",
    "finished_at": "2026-12-08T10:12:00+00:00",
    "prompt_versions": {"overpotential": "v2+abc"},
    "summary": {"total": 1, "analysed": 1, "reused": 0, "failed": 0},
}
ROW = {
    "run_id": "run1",
    "method": "prompted",
    "rendition": "ocr",
    "property": "overpotential",
    "documents": 8,
    "missing": 0,
    "precision": 1.0,
    "recall": 1.0,
    "f1": 1.0,
    "accuracy": 1.0,
    "found_rate": 1.0,
    "value_precision": 0.8812,
    "value_recall": 0.53,
    "unverified_rate": None,
}
REPORT = {"created_at": "2026-12-08T11:00:00", "excluded_dois": ["10.1/x"], "rows": [ROW]}
FINDING: dict[str, Any] = {
    "doi": "10.1039/d3mh02090h",
    "property": "overpotential",
    "reported": True,
    "values": [
        {
            "quantity": "overpotential_mV",
            "value": 310.0,
            "unit": "mV",
            "material": "S-FeCo",
            "conditions": "500 mA cm-2",
            "evidence": {"quote": "η = 310 mV", "page": 5, "verified": True},
        }
    ],
    "statement": None,
}


def found(pattern, text, flags=0) -> re.Match[str]:
    """The first match of `pattern`; a failed test without one."""
    match = re.search(pattern, text, flags)
    if match is None:
        raise AssertionError(f"{pattern!r} is not in the text")
    return match


class FakeBackend:
    """Stands in for httpx.Client; answers by method and path.

    A route answers (status, body): a dict as JSON, a str as text, or an httpx.Response as it
    is. Every request is recorded in `calls` as (method, path, json), and with all its keyword
    arguments in `requests`.
    """

    def __init__(self, routes, calls, requests=None):
        self.routes = routes
        self.calls = calls
        self.requests = requests if requests is not None else []

    def __call__(self, timeout=None):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def request(self, method, url, **kwargs):
        path = httpx.URL(url).raw_path.decode()
        self.calls.append((method, path, kwargs.get("json")))
        self.requests.append((method, path, kwargs))
        status, body = self.routes.get((method, path.split("?")[0]), (404, {"detail": "nope"}))
        if isinstance(body, httpx.Response):
            return body
        if isinstance(body, str):
            return httpx.Response(status, text=body, request=httpx.Request(method, url))
        return httpx.Response(status, json=body, request=httpx.Request(method, url))


class AnalysisPageTest(SimpleTestCase):
    def backend(self, overrides=None):
        routes = {
            ("GET", "/pipeline/status"): (200, {"state": "idle", "message": "No pipeline."}),
            ("GET", "/analysis/status"): (200, {"state": "idle"}),
            ("GET", "/analysis/runs"): (200, {"runs": [RUN], "count": 1}),
            ("POST", "/pipeline"): (
                202,
                {"status": "started", "pipeline_id": "p1", "dois": ["a"], "missing_pdfs": ["b"]},
            ),
            ("POST", "/pipeline/cancel"): (200, {"status": "cancelling"}),
            ("POST", "/benchmark"): (200, REPORT),
            ("GET", "/analysis/runs/run1/findings"): (
                200,
                {"run": RUN, "findings": [FINDING], "count": 1},
            ),
            ("GET", "/analysis/runs/run1/findings.csv"): (200, "doi,property\n"),
        }
        routes.update(overrides or {})
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def test_the_pipeline_uses_ocr_with_figures_only_when_ticked(self):
        self.backend()
        page = self.client.get(reverse("analysis")).content.decode()
        boxes = re.findall(r'<input[^>]*name="renditions" value="(\w+)"([^>]*)>', page)
        self.assertEqual(
            {value: "checked" in rest for value, rest in boxes},
            {"ocr": True, "ocr_figures": False, "pypdf": False},
        )
        self.assertNotIn("skip_figures", page)
        for data in ({}, {"renditions": ["ocr", "ocr_figures"]}):
            self.client.post(reverse("analysis"), {"action": "start_pipeline", **data})
        bodies = [body for m, path, body in self.calls if (m, path) == ("POST", "/pipeline")]
        self.assertEqual([body["renditions"] for body in bodies], [["ocr"], ["ocr", "ocr_figures"]])
        for body in bodies:
            self.assertNotIn("read_figures", body)

    def test_evidence_from_a_figure_is_marked(self):
        for from_figure, count in ((True, 1), (False, 0)):
            value = FINDING["values"][0]
            evidence = {**value["evidence"], "from_figure": from_figure}
            finding = {**FINDING, "values": [{**value, "evidence": evidence}]}
            path = ("GET", "/analysis/runs/run1/findings")
            self.backend({path: (200, {"run": RUN, "findings": [finding], "count": 1})})
            response = self.client.get(reverse("analysis_run", args=["run1"]))
            self.assertContains(response, '<span class="status-badge status-warn"', count=count)

    def test_page_lists_runs(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Property Analysis")
        self.assertContains(response, reverse("analysis_run", args=["run1"]))
        self.assertContains(response, "prompted/ocr")
        self.assertNotContains(response, 'http-equiv="refresh"')

    def test_start_form_offers_the_run_scopes_and_benchmark_without_a_doi_textarea(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(
            response, '<input type="radio" name="scope" value="ground_truth" checked>', html=False
        )
        self.assertContains(
            response, '<input type="radio" name="scope" value="corpus">', html=False
        )
        self.assertContains(response, 'name="benchmark" checked')
        self.assertNotContains(response, "<textarea")

    def test_the_corpus_page_is_gone(self):
        self.backend()
        self.assertEqual(self.client.get("/corpus/").status_code, 404)
        self.assertEqual(self.client.get("/corpus/export.csv").status_code, 404)
        self.assertNotContains(self.client.get(reverse("analysis")), ">Corpus</a>")

    def test_reloads_while_running_and_offers_cancel(self):
        self.backend(
            {
                ("GET", "/pipeline/status"): (
                    200,
                    {
                        "state": "running",
                        "stage": "analysis",
                        "done": 3,
                        "total": 32,
                        "current": "prompted:10.1/a:overpotential",
                        "stages": [],
                    },
                )
            }
        )
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, 'http-equiv="refresh"')
        self.assertContains(response, "Cancel pipeline")
        self.assertContains(response, "3 / 32")

    def test_backend_down_shows_errors(self):
        self.backend({("GET", "/analysis/runs"): (502, {"detail": "Neo4j down"})})
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Neo4j down")

    def test_start_pipeline_posts_payload_and_redirects(self):
        self.backend()
        response = self.client.post(
            reverse("analysis"),
            {
                "action": "start_pipeline",
                "methods": ["retrieval"],
                "renditions": ["ocr", "pypdf"],
                "properties": ["overpotential"],
                "benchmark": "on",
            },
        )
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        method, path, body = next(c for c in self.calls if c[1] == "/pipeline")
        self.assertEqual(body["methods"], ["retrieval"])
        self.assertEqual(body["renditions"], ["ocr", "pypdf"])
        self.assertEqual(body["scope"], "ground_truth")
        self.assertNotIn("dois", body)
        self.assertTrue(body["benchmark"])
        self.assertFalse(body["overwrite_findings"])
        page = self.client.get(reverse("analysis"))
        self.assertContains(page, "Pipeline p1 started for 1 Documents. No PDF for: b.")

    def start(self, **form):
        self.client.post(reverse("analysis"), {"action": "start_pipeline", **form})
        return next(body for _, path, body in self.calls if path == "/pipeline")

    def started(self):
        return [body for _, path, body in self.calls if path == "/pipeline"]

    def test_stored_findings_are_reused_unless_another_choice_is_made(self):
        self.backend(
            {
                ("POST", "/pipeline"): (
                    202,
                    {"status": "started", "pipeline_id": "p1", "dois": ["a"], "seed": 4711},
                ),
                ("POST", "/pipeline/affected-runs"): (200, {"run_ids": [], "count": 0}),
            }
        )
        page = self.client.get(reverse("analysis")).content.decode()
        choices = re.findall(r'<input type="radio" name="findings" value="(\w+)"( checked)?>', page)
        self.assertEqual(choices, [("reuse", " checked"), ("ask_again", ""), ("overwrite", "")])

        for form, ask_again, overwrite in (
            ({}, False, False),
            ({"findings": "reuse"}, False, False),
            ({"findings": "ask_again"}, True, False),
            ({"findings": "overwrite"}, False, True),  # with no run affected: no question
        ):
            with self.subTest(form):
                response = self.client.post(
                    reverse("analysis"), {"action": "start_pipeline", **form}
                )
                self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
                body = self.started()[-1]
                self.assertEqual(
                    (body["ask_again"], body["overwrite_findings"]), (ask_again, overwrite)
                )
        self.assertEqual(len(self.started()), 4)
        # The seed the backend picked is named.
        self.assertContains(self.client.get(reverse("analysis")), "with seed 4711")

    def test_asking_again_needs_a_seed_that_is_sent(self):
        self.backend()
        form = {"findings": "ask_again", "seed": "", "seed_not_sent": "on", "prefilled_seed": "42"}
        self.client.post(reverse("analysis"), {"action": "start_pipeline", **form})
        self.assertEqual(self.started(), [])
        self.assertContains(self.client.get(reverse("analysis")), "needs a seed")
        # Unchanged from the registry's "not sent", it is no contradiction.
        form |= {"prefilled_seed": "", "prefilled_seed_not_sent": "on"}
        self.client.post(reverse("analysis"), {"action": "start_pipeline", **form})
        self.assertNotIn("seed", self.started()[0])

    def test_replacing_answers_names_the_affected_runs_and_starts_once_confirmed(self):
        affected = {"run_ids": ["run1", "run2"], "count": 2}
        self.backend({("POST", "/pipeline/affected-runs"): (200, affected)})
        form = {
            "action": "start_pipeline",
            "findings": "overwrite",
            "scope": "custom",
            "dois": ["10.1/a", '10.1/"b'],
            "methods": ["prompted"],
            "renditions": ["ocr", "pypdf"],
            "temperature": "0.5",
        }

        page = self.client.post(reverse("analysis"), form)

        self.assertContains(page, "2 older Analysis Runs")
        self.assertContains(page, reverse("analysis_run", args=["run2"]))
        self.assertEqual(self.started(), [])
        question = found(
            r'<form method="post" id="confirm-overwrite">(.*?)</form>',
            page.content.decode(),
            re.DOTALL,
        ).group(1)
        confirmed: dict[str, list[str]] = {}
        for name, value in re.findall(r'name="([^"]+)" value="([^"]*)"', question):
            confirmed.setdefault(name, []).append(unescape(value))
        response = self.client.post(reverse("analysis"), confirmed)
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        [body] = self.started()
        asked = [body for _, path, body in self.calls if path == "/pipeline/affected-runs"]
        self.assertEqual(asked, [body, body])
        self.assertEqual(body["dois"], ["10.1/a", '10.1/"b'])
        self.assertEqual((body["methods"], body["temperature"]), (["prompted"], 0.5))

        # Other runs than were confirmed, also just as many: asked anew.
        for run_ids in (["run1", "run2", "run3"], ["run1", "run3"]):
            affected |= {"run_ids": run_ids, "count": len(run_ids)}
            self.assertContains(
                self.client.post(reverse("analysis"), confirmed),
                f"{len(run_ids)} older Analysis Runs",
            )
            self.assertEqual(len(self.started()), 1)

        # None left, as the confirmed ones were deleted: nothing to ask.
        affected |= {"run_ids": [], "count": 0}
        self.client.post(reverse("analysis"), confirmed)
        self.assertEqual(len(self.started()), 2)

    def test_replacing_answers_starts_nothing_when_the_runs_cannot_be_counted(self):
        self.backend({("POST", "/pipeline/affected-runs"): (503, {"detail": "Neo4j down"})})
        self.client.post(reverse("analysis"), {"action": "start_pipeline", "findings": "overwrite"})
        self.assertEqual(self.started(), [])
        self.assertContains(self.client.get(reverse("analysis")), "Neo4j down")

    def test_the_run_page_shows_the_seed_and_why_findings_failed(self):
        failed = [
            {"doi": f"10.1/{i}", "property": "stability", "error": f"rejected <seed> {i}"}
            for i in range(25)
        ]
        run = {**RUN, "max_tokens": 2048, "seed": 4711}
        path = ("GET", "/analysis/runs/run1/findings")
        self.backend({path: (200, {"run": run, "findings": [], "count": 0, "failed": failed})})
        page = self.client.get(reverse("analysis_run", args=["run1"]))
        self.assertContains(page, '<span class="kv-value seed">4711</span>')
        self.assertContains(page, "Failed Findings (25)")
        self.assertContains(page, "rejected &lt;seed&gt; 0")
        self.assertContains(page, "rejected &lt;seed&gt;", count=20)
        self.assertContains(page, "and 5 more")

        self.backend()
        page = self.client.get(reverse("analysis_run", args=["run1"]))
        self.assertNotContains(page, "Failed Findings")

    def test_whole_corpus_scope_is_sent_with_benchmark(self):
        self.backend()
        body = self.start(scope="corpus", benchmark="on")
        self.assertEqual(body["scope"], "corpus")
        self.assertTrue(body["benchmark"])
        self.assertNotIn("dois", body)

    def test_selected_documents_send_the_ticked_dois_instead_of_a_scope(self):
        self.backend()
        body = self.start(scope="custom", dois=["10.1/a", " 10.1/b ", ""], benchmark="on")
        self.assertEqual(body["dois"], ["10.1/a", "10.1/b"])
        self.assertNotIn("scope", body)
        self.assertTrue(body["benchmark"])

    def test_selected_documents_without_any_ticked_start_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("analysis"), {"action": "start_pipeline", "scope": "custom"}
        )
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        self.assertNotIn("/pipeline", [path for _, path, _ in self.calls])
        self.assertContains(self.client.get(reverse("analysis")), "No Documents selected.")

    def test_start_conflict_is_shown(self):
        self.backend({("POST", "/pipeline"): (409, {"detail": "A pipeline is running"})})
        self.client.post(reverse("analysis"), {"action": "start_pipeline"})
        self.assertContains(self.client.get(reverse("analysis")), "A pipeline is running")

    def test_benchmark_selected_runs(self):
        self.backend()
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1"]}
        )
        self.assertContains(response, "0.88")
        self.assertContains(response, "?runs=run1")
        body = next(c for c in self.calls if c[1] == "/benchmark")[2]
        self.assertEqual(body, {"run_ids": ["run1"]})

    def test_the_benchmark_downloads_name_every_ticked_run_in_order(self):
        # Also run0, which has no rows: its Prompt Set Versions still decide which Documents are
        # left out, so a download without it would score others than the table.
        self.backend()
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1", "run0"]}
        )
        self.assertContains(response, reverse("benchmark_csv") + "?runs=run1,run0", count=2)

    def test_benchmark_warns_about_possibly_incomplete_documents(self):
        doi = "10.1016/j.jechem.2022.08.019"
        for names, count in (([doi], 1), ([], 0)):
            report = {**REPORT, "possibly_incomplete": names}
            pipeline = {"state": "completed", "benchmark": report}
            self.backend(
                {
                    ("POST", "/benchmark"): (200, report),
                    ("GET", "/pipeline/status"): (200, pipeline),
                }
            )
            ticked = {"action": "benchmark", "run_ids": ["run1"]}
            for response in (
                self.client.post(reverse("analysis"), ticked),
                self.client.get(reverse("analysis")),  # the last pipeline's
            ):
                self.assertContains(response, "Possibly incomplete", count=count)
                self.assertContains(response, doi, count=count)

    def test_benchmark_groups_are_labelled_by_all_their_dimensions(self):
        new = {
            **ROW,
            "model": "ministral",
            "temperature": 0.0,
            "max_tokens": 2048,
            "top_p": None,
            "reasoning_effort": "high",
            "seed": 1,
            "presence_penalty": 0.0,
            "top_k": None,
            "use_json_schema": False,
        }
        old = {
            **ROW,
            "run_id": "run0",
            "model": "ministral",
            "temperature": None,
            "max_tokens": None,
        }
        self.backend({("POST", "/benchmark"): (200, {**REPORT, "rows": [new, old]})})
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1", "run0"]}
        )
        html = response.content.decode()
        table = html[html.index('id="benchmark"') :]
        for header in ("Model", *PARAMETER_HEADERS):
            self.assertIn(f"<th>{header}</th>", table)
        self.assertIn(
            '<td class="wrap">ministral</td><td class="temperature">0.0</td><td class="max-tokens">2048</td>'
            '<td class="top-p">–</td><td class="reasoning-effort">high</td>'
            '<td class="seed">1</td><td class="presence-penalty">0.0</td>'
            '<td class="top-k">–</td><td class="json-schema">off</td>',
            table,
        )
        # Runs stored before the values were recorded are their own group, all "?".
        self.assertIn(
            '<td class="wrap">ministral</td><td class="temperature">?</td><td class="max-tokens">?</td>'
            '<td class="top-p">?</td><td class="reasoning-effort">?</td>'
            '<td class="seed">?</td><td class="presence-penalty">?</td>'
            '<td class="top-k">?</td><td class="json-schema">?</td>',
            table,
        )

    def test_benchmark_rows_show_the_prompt_version_of_their_property(self):
        rows = [
            {**ROW, "prompt_version": "v3+aaa"},
            {**ROW, "property": "stability", "prompt_version": "v12+bbb"},
            {**ROW, "property": "activation_energy", "prompt_version": ""},
        ]
        self.backend({("POST", "/benchmark"): (200, {**REPORT, "rows": rows})})
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1"]}
        )
        self.assertContains(response, ">Prompt Set Version</th>")
        for prop, version in (
            ("overpotential", "v3+aaa"),
            ("stability", "v12+bbb"),
            ("activation_energy", "?"),
        ):
            self.assertRegex(
                response.content.decode(),
                rf'<td>{prop}</td>\s*<td class="prompt-set-version">{re.escape(version)}</td>',
            )

    def test_benchmark_rows_show_the_settings_and_figure_values(self):
        settings = "top_k=8;chunks=600/150;embedding=nomic"
        with_figures = {
            **ROW,
            "method": "retrieval",
            "chunk_version": "small",
            "settings": settings,
            "figure_documents": 3,
        }
        without = {**ROW, "run_id": "run0", "settings": "pages", "figure_documents": 0}
        self.backend({("POST", "/benchmark"): (200, {**REPORT, "rows": [with_figures, without]})})
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1", "run0"]}
        )
        for cell in (
            '<td class="chunk-version">small</td>',
            f'<td class="settings wrap">{settings}</td>',
            '<td class="figure-documents">3</td>',
            '<td class="settings wrap">pages</td>',
            '<td class="figure-documents">none</td>',
        ):
            self.assertContains(response, cell, html=True)

    def test_the_start_form_says_what_asking_again_does_to_the_benchmark_and_older_runs(self):
        self.backend()
        page = self.client.get(reverse("analysis"))
        for said in (
            "a separate configuration in the Benchmark",
            "At temperature 0 the answers will mostly be the same",
            "the older runs that share these Findings change too",
        ):
            self.assertContains(page, said)

    def test_benchmark_without_selection_benchmarks_nothing(self):
        self.backend()
        response = self.client.post(reverse("analysis"), {"action": "benchmark", "run_ids": [""]})
        self.assertNotIn("/benchmark", [path for _, path, _ in self.calls])
        self.assertContains(response, "No Analysis Runs selected.")

    def test_benchmark_keeps_the_ticked_runs_ticked_and_the_scope_filter(self):
        run = {**RUN, "scope": "ground_truth"}
        self.backend({("GET", "/analysis/runs"): (200, {"runs": [run], "count": 1})})
        response = self.client.post(
            reverse("analysis") + "?scope=ground_truth",
            {"action": "benchmark", "run_ids": ["run1"]},
        )
        self.assertContains(response, 'name="run_ids" value="run1" checked', html=False)
        self.assertContains(response, 'href="?scope=ground_truth" aria-current="page"', html=False)

    def test_a_post_after_select_latest_keeps_the_posted_ticks(self):
        older = {**RUN, "id": "run0", "started_at": "2026-12-01T10:00:00+00:00"}
        self.backend({("GET", "/analysis/runs"): (200, {"runs": [RUN, older], "count": 2})})
        response = self.client.post(
            reverse("analysis") + "?scope=all&select=latest",
            {"action": "benchmark", "run_ids": ["run0"]},
        )
        self.assertContains(response, 'name="run_ids" value="run0" checked', html=False)
        self.assertNotContains(response, 'name="run_ids" value="run1" checked', html=False)

    def test_benchmark_without_ground_truth_overlap_is_a_notice_not_an_error(self):
        self.backend(
            {("POST", "/benchmark"): (400, {"detail": "No Ground Truth Documents in scope"})}
        )
        response = self.client.post(reverse("analysis"), {"action": "benchmark", "run_ids": ["c1"]})
        self.assertContains(
            response,
            '<p class="note" id="benchmark-notice">No Ground Truth Documents in scope: '
            "the ticked runs have nothing to benchmark.</p>",
            html=True,
        )
        self.assertNotContains(response, "backend returned 400")

    def test_delete_selected_runs(self):
        self.backend(
            {
                ("DELETE", "/analysis/runs/run1"): (200, {"run_id": "run1", "findings_removed": 3}),
                ("DELETE", "/analysis/runs/run2"): (409, {"detail": "Indexing is running"}),
            }
        )
        response = self.client.post(
            reverse("analysis"), {"action": "delete_runs", "run_ids": ["run1", "run2"]}
        )
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        deletes = [c[1] for c in self.calls if c[0] == "DELETE"]
        self.assertEqual(deletes, ["/analysis/runs/run1", "/analysis/runs/run2"])
        page = self.client.get(reverse("analysis"))
        self.assertContains(page, "Deleted 1 Analysis Run(s); 3 Property Findings removed.")
        self.assertContains(page, "/analysis/runs/run2: backend returned 409: Indexing is running")

    def test_delete_without_selection_deletes_nothing(self):
        self.backend()
        self.client.post(reverse("analysis"), {"action": "delete_runs"})
        self.assertFalse([c for c in self.calls if c[0] == "DELETE"])
        self.assertContains(self.client.get(reverse("analysis")), "No Analysis Runs selected.")

    def test_page_offers_delete_selected_runs(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, 'value="delete_runs"')

    def test_run_page_deletes_the_run_and_returns_to_the_analysis_page(self):
        self.backend(
            {("DELETE", "/analysis/runs/run1"): (200, {"run_id": "run1", "findings_removed": 1})}
        )
        self.assertContains(self.client.get(reverse("analysis_run", args=["run1"])), "Delete run")
        response = self.client.post(reverse("analysis_run", args=["run1"]), {"action": "delete"})
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        self.assertContains(
            self.client.get(reverse("analysis")),
            "Deleted 1 Analysis Run(s); 1 Property Findings removed.",
        )

    def test_run_page_shows_a_refused_delete(self):
        self.backend({("DELETE", "/analysis/runs/run1"): (409, {"detail": "Indexing is running"})})
        response = self.client.post(reverse("analysis_run", args=["run1"]), {"action": "delete"})
        self.assertRedirects(
            response, reverse("analysis_run", args=["run1"]), fetch_redirect_response=False
        )
        page = self.client.get(reverse("analysis_run", args=["run1"]))
        self.assertContains(page, "Indexing is running")

    def test_run_page_shows_findings_with_evidence(self):
        self.backend()
        response = self.client.get(reverse("analysis_run", args=["run1"]))
        self.assertContains(response, "S-FeCo")
        self.assertContains(response, "η = 310 mV")
        self.assertContains(response, "p5")
        response = self.client.get(reverse("analysis_run", args=["run1"]) + "?property=stability")
        self.assertContains(response, "No Findings for this Property")

    def run_page(self, run, findings):
        self.backend(
            {
                ("GET", "/analysis/runs/run1/findings"): (
                    200,
                    {"run": run, "findings": findings, "count": len(findings)},
                )
            }
        )
        return self.client.get(reverse("analysis_run", args=["run1"]))

    def test_the_trace_column_links_each_finding_to_its_trace(self):
        own = "https://langfuse.example/project/p1/traces/t-run1"
        earlier = "https://langfuse.example/project/p1/traces/t-run0"  # a reused Finding
        findings = [
            {**FINDING, "doi": "10.1/a", "langfuse_trace_url": own},
            {**FINDING, "doi": "10.1/b", "langfuse_trace_url": earlier},
            {**FINDING, "doi": "10.1/c", "langfuse_trace_url": None},
            {**FINDING, "doi": "10.1/d"},  # an older payload without the field
        ]
        response = self.run_page(RUN, findings)
        self.assertContains(response, "<th>Trace</th>", html=False)
        for url in (own, earlier):
            self.assertContains(
                response,
                f'<td class="trace"><a href="{url}" target="_blank" rel="noopener">Trace ↗</a></td>',
                html=False,
            )
        self.assertContains(response, '<td class="trace"></td>', count=2, html=False)

    def test_without_a_linked_finding_there_is_no_trace_column(self):
        findings = [{**FINDING, "langfuse_trace_url": None}, {**FINDING, "doi": "10.1/d"}]
        response = self.run_page(RUN, findings)
        self.assertNotContains(response, "<th>Trace</th>", html=False)
        self.assertNotContains(response, 'class="trace"', html=False)

    def test_the_run_page_links_a_traced_run_to_its_session(self):
        session = "https://langfuse.example/project/p1/sessions/run1"
        response = self.run_page({**RUN, "langfuse_session_url": session}, [FINDING])
        self.assertContains(
            response,
            f'<a class="btn btn-link" href="{session}" target="_blank" rel="noopener">'
            "Langfuse Session ↗</a>",
            html=True,
        )

    def test_the_run_page_has_no_session_link_without_one(self):
        for run in ({**RUN, "langfuse_session_url": None}, RUN):
            response = self.run_page(run, [FINDING])
            self.assertNotContains(response, "Langfuse Session")

    def test_the_doi_of_a_finding_opens_its_document_without_a_page(self):
        response = self.run_page(RUN, [FINDING])
        self.assertContains(
            response,
            '<td class="nowrap"><a href="/document/view/10.1039/d3mh02090h/" target="_blank"'
            ' rel="noopener" title="Open the PDF beside its Ground Truth">'
            "10.1039/d3mh02090h</a></td>",
            html=True,
        )

    PAGE_5_LINK = (
        '<a href="/document/view/10.1039/d3mh02090h/?page=5" target="_blank" rel="noopener"'
        ' title="Open the PDF at page 5">p5</a>'
    )

    def test_the_page_of_a_values_evidence_opens_the_pdf_there(self):
        self.assertContains(self.run_page(RUN, [FINDING]), self.PAGE_5_LINK, count=1, html=True)

    def test_the_page_of_a_statements_evidence_opens_the_pdf_there(self):
        evidence = {"quote": "Iron is cheap.", "page": 5, "verified": True}
        statement = {"text": "Uses cheap metals", "evidence": evidence}
        response = self.run_page(RUN, [{**FINDING, "values": [], "statement": statement}])
        self.assertContains(response, self.PAGE_5_LINK, count=1, html=True)

    def test_a_doi_that_no_address_can_hold_leaves_the_page_as_text(self):
        response = self.run_page(RUN, [{**FINDING, "doi": "10.1000/a\n10.1000/b"}])
        self.assertNotContains(response, "/document/view/")
        quote = response.content.decode().split('<blockquote class="quote">')[1]
        quote = quote.split("</blockquote>")[0]
        self.assertIn("p5", quote)
        self.assertNotIn("<a ", quote)

    def test_evidence_without_a_page_has_no_link(self):
        evidence = {"quote": "a quote on no known page", "page": None, "verified": False}
        value = {**FINDING["values"][0], "evidence": evidence}
        statement = {"text": "Uses cheap metals", "evidence": evidence}
        finding = {**FINDING, "values": [value], "statement": statement}
        response = self.run_page(RUN, [finding])
        self.assertContains(response, "a quote on no known page", count=2)
        self.assertNotContains(response, "?page=")
        self.assertNotContains(response, "pNone")

    def test_csv_downloads_are_proxied(self):
        self.backend()
        response = self.client.get(reverse("analysis_run_csv", args=["run1"]))
        self.assertEqual(response["Content-Type"], "text/csv; charset=utf-8")
        self.assertIn("findings_run1.csv", response["Content-Disposition"])
        response = self.client.get(reverse("benchmark_csv") + "?runs=run1&format=documents")
        self.assertIn("benchmark_documents.csv", response["Content-Disposition"])
        method, path, body = self.calls[-1]
        self.assertEqual(
            (method, path, body), ("POST", "/benchmark?format=documents.csv", {"run_ids": ["run1"]})
        )


def corpus_document(
    doi,
    pypdf=("exists", "indexed"),
    ocr=("missing", "not_indexed"),
    ocr_figures=("missing", "not_indexed"),
):
    def rendition(extraction, indexing):
        return {
            "extraction": {"state": extraction, "written_at": "2026-12-08T10:00:00", "error": None},
            "indexing": {"state": indexing, "chunk_count": 3, "indexed_at": None, "error": None},
        }

    return {
        "doi": doi,
        "file_name": doi.replace("/", "_") + ".pdf",
        "size_bytes": 10,
        "added_at": "2026-12-08T09:00:00",
        "in_ground_truth": True,
        "renditions": {
            "pypdf": rendition(*pypdf),
            "ocr": rendition(*ocr),
            "ocr_figures": rendition(*ocr_figures),
        },
    }


DOI_A = "10.1002/adfm.202107862"
DOI_B = "10.1039/d3mh02090h"


def service(name, state="up"):
    return health.ServiceHealth(name, "http://x", None, state, "detail")


NO_PDF = "10.1000/no-pdf"
GROUND_TRUTH: dict[str, Any] = {
    "document_count": 2,
    "material_count": 80,
    "documents": [
        {
            "doi": NO_PDF,
            "material_count": 3,
            "covered_properties": ["overpotential"],
            "source_file": "other.csv",
            "imported_at": "2026-12-20T09:00:00+00:00",
        },
        {
            "doi": DOI_A,
            "material_count": 77,
            "covered_properties": ["overpotential", "stability"],
            "source_file": "first.xlsx",
            "imported_at": "2026-12-10T09:00:00+00:00",
        },
    ],
}
IMPORTED = {
    "added": [],
    "skipped": [],
    "replaced": [],
    "conflicts": [],
    "orphan_rows": [],
    "unparsed_cell_count": 0,
}


class DocumentPageTest(SimpleTestCase):
    def backend(self, overrides=None, health_state="up"):
        documents = [
            corpus_document(DOI_A),
            corpus_document(DOI_B, pypdf=("exists", "stale"), ocr=("failed", "not_indexed")),
        ]
        routes = {
            ("GET", "/documents"): (200, {"documents": documents, "count": 2, "index_error": None}),
            ("GET", "/extract/status"): (200, {"state": "idle", "message": "No extraction."}),
            ("GET", "/renditions/index/status"): (
                200,
                {"state": "idle", "message": "No Indexing."},
            ),
            ("GET", "/pipeline/status"): (200, {"state": "idle"}),
            ("GET", "/analysis/status"): (200, {"state": "idle"}),
            ("POST", "/extract/batch"): (202, {"status": "started"}),
            ("POST", "/renditions/index"): (202, {"status": "started"}),
            ("POST", "/upload"): (
                200,
                {
                    "status": "partial",
                    "files": [
                        {"file_name": "a.pdf", "status": "stored", "doi": "10.1/a"},
                        {"file_name": "b.pdf", "status": "rejected", "error": "not a DOI"},
                    ],
                    "extraction": {"status": "started", "methods": ["pypdf"]},
                },
            ),
            ("DELETE", f"/documents/{DOI_A}"): (
                200,
                {
                    "doi": DOI_A,
                    "renditions_removed": ["pypdf"],
                    "chunks_removed": 3,
                    "chunk_error": None,
                },
            ),
            ("GET", f"/documents/{DOI_A}/renditions/ocr"): (200, "# Page text\n\n## Page 1\n"),
            ("GET", "/ground-truth"): (200, GROUND_TRUTH),
            ("POST", "/ground-truth/import"): (200, IMPORTED),
            ("DELETE", "/ground-truth"): (200, {"removed": 2}),
            ("DELETE", f"/ground-truth/{NO_PDF}"): (200, {"doi": NO_PDF}),
        }
        routes.update(overrides or {})
        self.calls, self.requests = [], []
        for target in (
            patch.object(
                analysis_views.httpx, "Client", FakeBackend(routes, self.calls, self.requests)
            ),
            patch.object(
                document_views,
                "_service_health",
                return_value={
                    "ocr": service("OCR Server", health_state),
                    "embed": service("Embedding Server"),
                    "neo4j": service("Neo4j"),
                },
            ),
        ):
            target.start()
            self.addCleanup(target.stop)

    def posted(self, method, path):
        return [body for m, p, body in self.calls if m == method and p == path]

    def test_lists_documents_with_rendition_states(self):
        self.backend()
        response = self.client.get(reverse("documents"))
        content = response.content.decode()
        self.assertContains(response, DOI_A)
        self.assertIn("stale", content)
        self.assertIn("Re-extract", content)
        self.assertIn("Re-index", content)
        self.assertIn(reverse("rendition", args=["pypdf", DOI_A]), content)
        self.assertNotIn('http-equiv="refresh"', content)

    def tables(self, overrides=None):
        """The HTML of the page's three tables with Documents, by their data-pages name."""
        self.backend(overrides)
        content = self.client.get(reverse("documents")).content.decode()
        return {
            name: content.split(f'data-pages="{name}"', 1)[1].split("</table>", 1)[0]
            for name in ("ground-truth", "documents", "not-ready")
            if f'data-pages="{name}"' in content
        }

    def test_each_doi_opens_the_pdf_beside_its_ground_truth_in_a_new_tab(self):
        tables = self.tables()
        for name, dois in (
            ("ground-truth", [NO_PDF, DOI_A]),
            ("documents", [DOI_A, DOI_B]),
            ("not-ready", [DOI_B, DOI_B]),
        ):
            with self.subTest(name):
                links = re.findall(
                    r'<a href="(/document/view/[^"]*)"([^>]*)>(.*?)</a>', tables[name]
                )
                self.assertEqual(
                    [(href, text) for href, _, text in links],
                    [(f"/document/view/{doi}/", doi) for doi in dois],
                )
                for _, attributes, _ in links:
                    self.assertIn('target="_blank"', attributes)
                    self.assertIn('title="Open the PDF beside its Ground Truth"', attributes)

    def test_a_stored_doi_that_no_address_can_hold_is_shown_as_text(self):
        # From a cell with two lines, which imports accepted once.
        document = GROUND_TRUTH["documents"][0] | {"doi": "10.1000/a\n10.1000/b"}
        stored = GROUND_TRUTH | {"documents": [document]}
        table = self.tables({("GET", "/ground-truth"): (200, stored)})["ground-truth"]
        self.assertIn('<td class="nowrap">10.1000/a\n10.1000/b', table)

    def test_ground_truth_without_a_pdf_has_a_badge(self):
        table = self.tables()["ground-truth"]
        self.assertEqual(table.count(">no PDF</span>"), 1)
        self.assertIn(">no PDF</span>", table.split(DOI_A, 1)[0])

    def test_no_badge_when_the_documents_could_not_be_loaded(self):
        table = self.tables({("GET", "/documents"): (500, {"detail": "broken"})})["ground-truth"]
        self.assertIn(NO_PDF, table)
        self.assertNotIn("no PDF", table)

    def test_shows_readiness_per_rendition_without_calling_corpus(self):
        self.backend()
        response = self.client.get(reverse("documents"))
        self.assertContains(response, "2 extracted · 1 indexed")
        self.assertContains(response, "0 extracted · 0 indexed")
        self.assertNotIn(("GET", "/corpus"), [(m, p) for m, p, _ in self.calls])

    def test_lists_documents_not_ready_with_delete(self):
        failed = corpus_document(DOI_B, pypdf=("exists", "stale"), ocr=("failed", "not_indexed"))
        failed["renditions"]["ocr"]["extraction"]["error"] = "OCR server timed out"
        listing = {"documents": [corpus_document(DOI_A), failed], "count": 2, "index_error": None}
        self.backend({("GET", "/documents"): (200, listing)})
        content = self.client.get(reverse("documents")).content.decode()
        self.assertIn("Documents not ready", content)
        not_ready = content.split("Documents not ready", 1)[1]
        self.assertIn("OCR server timed out", not_ready)
        rows = not_ready.split("</table>")[0]
        self.assertEqual(rows.count(f">{DOI_B}</a>"), 2)
        self.assertNotIn(f">{DOI_A}</a>", rows)
        self.assertIn('name="action" value="delete"', not_ready)

    def test_the_not_ready_note_says_where_a_document_to_fix_may_hide(self):
        self.backend()
        note = " ".join(self.client.get(reverse("documents")).content.decode().split())
        self.assertIn(
            "These Documents get no Property Findings for that Rendition until the problem is fixed: "
            "re-extract or re-index them in the Documents table below, or delete them. There, a "
            "Document may be on another page, and a Rendition may be hidden in the Columns menu.",
            note,
        )

    def test_both_tables_have_paging_controls_that_need_javascript_and_a_place_for_a_menu(self):
        self.backend()
        content = self.client.get(reverse("documents")).content.decode()
        for name, label in (("documents", "Documents per page"), ("not-ready", "Rows per page")):
            with self.subTest(name):
                self.assertEqual(content.count(f'data-pages="{name}"'), 1)
                self.assertEqual(content.count(f'data-columns-menu="{name}"'), 1)
                pager = content.split(f'<span id="{name}-pager"', 1)[1]
                self.assertIn(" hidden>", pager.split("\n", 1)[0])
                self.assertIn(label, pager.split("</span>", 1)[0])
        self.assertInHTML('<th><span class="sr-only">Actions</span></th>', content, count=2)

    def test_a_table_without_rows_is_left_out_with_its_controls(self):
        ready = {("GET", "/documents"): (200, {"documents": [corpus_document(DOI_A)]})}
        failed = corpus_document(DOI_B, ocr=("failed", "not_indexed"))
        for overrides, query, documents, not_ready in (
            (ready, "", 1, 0),
            ({("GET", "/documents"): (200, {"documents": [failed]})}, "?show=incomplete", 0, 1),
            ({("GET", "/documents"): (200, {"documents": []})}, "", 0, 0),
        ):
            with self.subTest(documents=documents, not_ready=not_ready):
                self.backend(overrides)
                response = self.client.get(reverse("documents") + query)
                self.assertContains(response, 'data-pages="documents"', count=documents)
                self.assertContains(response, 'id="documents-pager"', count=documents)
                self.assertContains(response, 'data-pages="not-ready"', count=not_ready)
                self.assertContains(response, 'id="not-ready-pager"', count=not_ready)

    def incomplete_backend(self):
        """A is possibly incomplete, B is not, and C is unknown."""
        documents = [
            {**corpus_document(doi), "possibly_incomplete": flag}
            for doi, flag in ((DOI_A, True), (DOI_B, False), ("10.1/c", None))
        ]
        self.backend({("GET", "/documents"): (200, {"documents": documents, "count": 3})})

    def test_flags_and_counts_possibly_incomplete_documents(self):
        self.incomplete_backend()
        response = self.client.get(reverse("documents"))
        self.assertContains(response, '<span class="status-badge status-warn incomplete"', count=1)
        self.assertContains(response, "Possibly incomplete (1)")
        self.assertContains(response, 'href="?show=incomplete"')

    def test_filters_the_possibly_incomplete_documents(self):
        self.incomplete_backend()
        response = self.client.get(reverse("documents") + "?show=incomplete")
        table = response.content.decode().split("GET /documents", 1)[1]
        self.assertIn(DOI_A, table)
        self.assertNotIn(DOI_B, table)
        self.assertNotIn("10.1/c", table)
        # Only the table is filtered: the counts stay about every Document.
        self.assertContains(response, "All (3)")
        self.assertContains(response, "3 extracted · 3 indexed")

    def test_the_filter_stays_after_an_action_and_with_a_chunk_version(self):
        self.incomplete_backend()
        response = self.client.post(
            reverse("documents") + "?show=incomplete", {"action": "delete", "doi": DOI_A}
        )
        self.assertRedirects(
            response, reverse("documents") + "?show=incomplete", fetch_redirect_response=False
        )
        response = self.client.get(reverse("documents") + "?show=incomplete")
        self.assertContains(response, '<input type="hidden" name="show" value="incomplete">')

    def test_no_filter_without_possibly_incomplete_documents(self):
        self.backend()
        self.assertNotContains(self.client.get(reverse("documents")), "ossibly incomplete")

    def test_failed_extraction_is_not_counted_as_indexed_and_failed_indexing_is_listed(self):
        document = corpus_document(DOI_A, pypdf=("exists", "failed"), ocr=("failed", "indexed"))
        document["renditions"]["pypdf"]["indexing"]["error"] = "Neo4j write failed"
        listing = {"documents": [document], "count": 1, "index_error": "Neo4j is down"}
        self.backend({("GET", "/documents"): (200, listing)})
        content = self.client.get(reverse("documents")).content.decode()
        readiness, not_ready = content.split("Documents not ready", 1)
        self.assertIn("1 extracted · 0 indexed", readiness)
        self.assertIn("0 extracted · 0 indexed", readiness)
        self.assertIn("Indexing states unknown: Neo4j is down", readiness)
        self.assertIn("Neo4j write failed", not_ready)
        self.assertIn("<td>indexing</td>", not_ready)
        self.assertIn("<td>extraction</td>", not_ready)

    def test_no_documents_not_ready_card_when_all_are_fine(self):
        self.backend({("GET", "/documents"): (200, {"documents": [corpus_document(DOI_A)]})})
        self.assertNotContains(self.client.get(reverse("documents")), "Documents not ready")

    def test_ocr_actions_are_disabled_when_the_ocr_server_is_down(self):
        self.backend(health_state="not running")
        content = self.client.get(reverse("documents")).content.decode()
        self.assertIn("OCR Server is not running", content)
        for value, blocked in (("pypdf", False), ("ocr", True), ("ocr_figures", True)):
            with self.subTest(value):
                upload = found(rf'<input[^>]*name="extract" value="{value}"[^>]*>', content)
                self.assertEqual("disabled" in upload[0], blocked)
                pending = content.split(f'id="extract-pending-{value}"', 1)[1].split("</form>")[0]
                self.assertEqual("OCR Server is not running" in pending, blocked)
                # In the table: each Rendition's own Extract form.
                cell = found(
                    rf'name="action" value="extract">(?:(?!</form>).)*value="{value}"'
                    r"(?:(?!</form>).)*</form>",
                    content,
                    re.DOTALL,
                )
                self.assertEqual("OCR Server is not running" in cell[0], blocked)

    def test_busy_job_disables_actions_and_reloads(self):
        self.backend({("GET", "/renditions/index/status"): (200, {"state": "running", "done": 1})})
        content = self.client.get(reverse("documents")).content.decode()
        self.assertIn('http-equiv="refresh"', content)
        self.assertIn("Indexing is running", content)

    def test_extract_one_rendition(self):
        self.backend()
        response = self.client.post(
            reverse("documents"),
            {"action": "extract", "doi": DOI_A, "rendition": "ocr", "overwrite": "1"},
        )
        self.assertRedirects(response, reverse("documents"), fetch_redirect_response=False)
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A], "methods": ["ocr"], "overwrite": True}],
        )

    def test_extract_pending_picks_missing_and_failed(self):
        self.backend()
        self.client.post(reverse("documents"), {"action": "extract_pending", "rendition": "ocr"})
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A, DOI_B], "methods": ["ocr"], "overwrite": False}],
        )

    def test_shows_extracts_and_indexes_ocr_with_figures_on_its_own(self):
        document = corpus_document(DOI_A, ocr_figures=("exists", "not_indexed"))
        self.backend(
            {("GET", "/documents"): (200, {"documents": [document, corpus_document(DOI_B)]})}
        )
        response = self.client.get(reverse("documents"))
        self.assertContains(response, "<th>OCR with figures</th>", html=True)
        self.assertContains(response, reverse("rendition", args=["ocr_figures", DOI_A]))
        self.assertContains(response, "Extract OCR with figures for 1 missing")
        self.assertContains(response, "Index OCR with figures for 1 that need it")
        self.assertContains(response, "1 extracted · 0 indexed", count=1)
        for action in ("extract_pending", "index_pending"):
            data = {"action": action, "rendition": "ocr_figures"}
            self.client.post(reverse("documents"), data)
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_B], "methods": ["ocr_figures"], "overwrite": False}],
        )
        self.assertEqual(
            self.posted("POST", "/renditions/index"),
            [{"rendition": "ocr_figures", "dois": [DOI_A], "overwrite": True}],
        )

    def test_the_page_has_no_switch_for_the_figures(self):
        self.backend()
        self.assertNotContains(self.client.get(reverse("documents")), "skip_figures")

    def figures_backend(self, overrides=None):
        """Every case of an OCR with figures Rendition; the DOIs say which."""
        done = {"read": 5, "values": 0, "failed": []}
        failed = {"read": 7, "values": 12, "failed": ["2:1_2_3_4"]}
        documents = []
        for doi, ocr, figures, earlier in (
            ("10.1000/failed-images", "exists", failed, False),
            ("10.1000/done", "exists", done, False),
            ("10.1000/never-read", "exists", None, None),
            ("10.1000/earlier", "exists", done, True),
            ("10.1000/unknown-origin", "exists", done, None),
            ("10.1000/no-ocr", "missing", None, None),
            ("10.1000/ocr-gone", "missing", failed, None),
        ):
            document = corpus_document(
                doi,
                ocr=(ocr, "not_indexed"),
                ocr_figures=("exists" if figures else "missing", "not_indexed"),
            )
            extraction = document["renditions"]["ocr_figures"]["extraction"]
            extraction |= {"figures": figures, "from_earlier_ocr": earlier}
            documents.append(document)
        listing = {"documents": documents, "count": len(documents), "index_error": None}
        self.backend(
            {
                ("GET", "/documents"): (200, listing),
                ("GET", "/extract/figures/status"): (200, {"state": "idle", "message": "None."}),
                ("POST", "/extract/figures"): (202, {"status": "started"}),
                ("POST", "/extract/figures/cancel"): (200, {"status": "cancelling"}),
                **(overrides or {}),
            }
        )

    def figures_row(self, doi):
        """The table row of one Document of figures_backend."""
        table = self.client.get(reverse("documents")).content.decode().split("GET /documents", 1)[1]
        return next(row for row in table.split("<tr>") if f">{doi}<" in row)

    def test_shows_how_far_the_figures_are_read(self):
        self.figures_backend()
        self.assertIn(
            "12 values from 7 figures, 1 failed", self.figures_row("10.1000/failed-images")
        )
        self.assertIn("0 values from 5 figures", self.figures_row("10.1000/done"))

    def test_offers_read_figures_where_it_would_do_something(self):
        self.figures_backend()
        self.assertContains(
            self.client.get(reverse("documents")), "Read figures for 3 Documents", count=1
        )
        for doi, offered in (
            ("10.1000/failed-images", True),
            ("10.1000/never-read", True),
            ("10.1000/earlier", True),
            ("10.1000/done", False),
            ("10.1000/unknown-origin", False),
            ("10.1000/no-ocr", False),
            ("10.1000/ocr-gone", False),
        ):
            with self.subTest(doi):
                self.assertEqual('value="figures"' in self.figures_row(doi), offered)

    def test_marks_only_a_rendition_known_to_be_from_an_earlier_ocr(self):
        self.figures_backend()
        self.assertContains(
            self.client.get(reverse("documents")), "from an earlier OCR</span>", count=1
        )
        row = self.figures_row("10.1000/earlier")
        self.assertIn("from an earlier OCR</span>", row)
        self.assertRegex(row, r'title="[^"]*Read figures[^"]*rebuilds it')

    def test_only_reading_figures_again_warns_of_stale_chunks(self):
        self.figures_backend()
        warning = "OCR with figures Chunk Sets are Stale afterwards"
        self.assertNotIn("Stale", self.figures_row("10.1000/never-read"))
        self.assertIn(warning, self.figures_row("10.1000/failed-images"))
        self.assertIn(warning, self.figures_row("10.1000/earlier"))
        self.assertContains(
            self.client.get(reverse("documents")),
            "2 of them already have an OCR with figures Rendition; those Chunk Sets are Stale afterwards.",
        )

    def test_reads_the_figures_of_one_document_or_of_all_that_need_it(self):
        self.figures_backend()
        self.client.post(
            reverse("documents"), {"action": "figures", "doi": "10.1000/failed-images"}
        )
        self.client.post(reverse("documents"), {"action": "figures_pending"})
        self.assertEqual(
            self.posted("POST", "/extract/figures"),
            [
                {"dois": ["10.1000/failed-images"]},
                {"dois": ["10.1000/failed-images", "10.1000/never-read", "10.1000/earlier"]},
            ],
        )

    def test_reading_figures_can_be_cancelled(self):
        running = {"state": "running", "done": 1, "total": 3, "current": "x, figure 2 of 9"}
        self.figures_backend({("GET", "/extract/figures/status"): (200, running)})
        response = self.client.get(reverse("documents"))
        self.assertContains(response, "x, figure 2 of 9")
        self.assertContains(response, "Reading figures is running")
        self.assertContains(response, 'value="cancel_figures"')
        self.client.post(reverse("documents"), {"action": "cancel_figures"})
        self.assertEqual(len(self.posted("POST", "/extract/figures/cancel")), 1)

    def ocr_registry(self):
        registry = {**REGISTRY, "default_ocr_model": "local-ocr"}
        return {("GET", "/llm/registry"): (200, {**REGISTRY_PAYLOAD, "registry": registry})}

    def test_ocr_model_parameters_are_prefilled_from_the_default_ocr_model(self):
        self.backend(self.ocr_registry())
        response = self.client.get(reverse("documents"))
        self.assertContains(response, "Model parameters")
        self.assertContains(response, "local-ocr")
        self.assertContains(response, 'name="temperature" value="0.0"')
        self.assertContains(response, 'name="max_tokens" value="16384"')
        self.assertContains(response, 'name="request_timeout" value="600.0"')

    def test_without_the_registry_the_ocr_parameters_are_blank_and_say_why(self):
        self.backend()
        response = self.client.get(reverse("documents"))
        self.assertContains(response, 'name="max_tokens" value=""')
        self.assertContains(response, "OCR model parameters unavailable")

    def test_changed_ocr_parameters_are_sent_with_the_extraction(self):
        for rendition in ("ocr", "ocr_figures"):
            with self.subTest(rendition):
                self.backend()
                self.client.post(
                    reverse("documents"),
                    {
                        "action": "extract_pending",
                        "rendition": rendition,
                        "temperature": "0.0",
                        "prefilled_temperature": "0.0",
                        "max_tokens": "32000",
                        "prefilled_max_tokens": "16384",
                        "request_timeout": "900",
                        "prefilled_request_timeout": "600.0",
                    },
                )
                self.assertEqual(
                    self.posted("POST", "/extract/batch"),
                    [
                        {
                            "dois": [DOI_A, DOI_B],
                            "methods": [rendition],
                            "overwrite": False,
                            "max_tokens": 32000,
                            "request_timeout": 900.0,
                        }
                    ],
                )

    def test_ocr_parameters_are_not_sent_for_pypdf(self):
        self.backend()
        self.client.post(
            reverse("documents"),
            {"action": "extract", "doi": DOI_A, "rendition": "pypdf", "max_tokens": "5"},
        )
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A], "methods": ["pypdf"], "overwrite": False}],
        )

    def test_an_ocr_parameter_out_of_bounds_starts_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("documents"),
            {"action": "extract", "doi": DOI_A, "rendition": "ocr", "request_timeout": "0"},
            follow=True,
        )
        self.assertContains(response, "request_timeout must be more than 0 seconds.")
        self.assertEqual(self.posted("POST", "/extract/batch"), [])

    def test_index_pending_picks_stale_and_not_indexed_with_overwrite(self):
        self.backend()
        self.client.post(reverse("documents"), {"action": "index_pending", "rendition": "pypdf"})
        self.assertEqual(
            self.posted("POST", "/renditions/index"),
            [{"rendition": "pypdf", "dois": [DOI_B], "overwrite": True}],
        )

    def test_upload_reports_each_file(self):
        self.backend()
        upload = SimpleUploadedFile("a.pdf", b"%PDF-1.7", content_type="application/pdf")
        response = self.client.post(
            reverse("documents"),
            {"action": "upload", "files": [upload], "extract": ["pypdf"]},
            follow=True,
        )
        self.assertContains(response, "stored as Document 10.1/a")
        self.assertContains(response, "b.pdf: not a DOI")
        self.assertContains(response, "Text Extraction (pypdf) started.")

    def test_upload_extracts_ocr_with_figures_only_when_ticked(self):
        self.backend()
        page = self.client.get(reverse("documents")).content.decode()
        box = found(r'<input[^>]*name="extract" value="ocr_figures"[^>]*>', page)
        self.assertNotIn("checked", box[0])
        for extract in (["pypdf"], ["ocr_figures"]):
            upload = SimpleUploadedFile("a.pdf", b"%PDF-1.7", content_type="application/pdf")
            self.client.post(
                reverse("documents"), {"action": "upload", "files": [upload], "extract": extract}
            )
        sent = [kwargs["data"] for _, path, kwargs in self.requests if path == "/upload"]
        self.assertEqual(sent, [{"extract": ["pypdf"]}, {"extract": ["ocr_figures"]}])

    def test_delete(self):
        self.backend()
        response = self.client.post(
            reverse("documents"), {"action": "delete", "doi": DOI_A}, follow=True
        )
        self.assertContains(response, "Its Property Findings are kept.")

    def test_conflict_is_shown(self):
        self.backend({("POST", "/extract/batch"): (409, {"detail": "Indexing is running"})})
        response = self.client.post(
            reverse("documents"),
            {"action": "extract", "doi": DOI_A, "rendition": "pypdf"},
            follow=True,
        )
        self.assertContains(response, "Indexing is running")

    def ground_truth_card(self):
        content = self.client.get(reverse("documents")).content.decode()
        return content.split('id="ground-truth"', 1)[1].split("</section>", 1)[0]

    def import_file(self, **fields):
        upload = SimpleUploadedFile("mine.csv", b"doi,material")
        return self.client.post(
            reverse("documents"),
            {"action": "ground_truth_import", "ground_truth": upload, **fields},
            follow=True,
        )

    def test_the_ground_truth_card_lists_every_document_also_one_without_a_pdf(self):
        self.backend()
        card = self.ground_truth_card()
        self.assertIn("2 Documents · 80 materials", card)
        row = card.split(f">{NO_PDF}</a>", 1)[1].split("</tr>", 1)[0]
        for text in (">3<", "overpotential", "other.csv", "2026-12-20T09:00:00"):
            self.assertIn(text, row)
        self.assertIn('name="action" value="ground_truth_delete"', row)
        self.assertIn(f'name="doi" value="{NO_PDF}"', row)
        self.assertIn(f">{DOI_A}</a>", card)

    def test_replacing_conflicting_documents_is_off_by_default(self):
        self.backend()
        box = found(r'<input[^>]*name="replace"[^>]*>', self.ground_truth_card())
        self.assertNotIn("checked", box[0])

    def test_every_ground_truth_delete_asks_for_confirmation(self):
        self.backend()
        forms = self.ground_truth_card().split("<form")[1:]
        deletes = [form for form in forms if 'value="ground_truth_delete' in form]
        self.assertEqual(len(deletes), 3)  # one per Document, and all
        for form in deletes:
            self.assertIn("return confirm(", form.split(">", 1)[0])

    def test_the_ground_truth_table_has_paging_controls(self):
        self.backend()
        card = self.ground_truth_card()
        self.assertEqual(card.count('data-pages="ground-truth"'), 1)
        pager = card.split('<span id="ground-truth-pager"', 1)[1]
        self.assertIn("Documents per page", pager.split("</span>", 1)[0])

    def test_the_ground_truth_card_with_nothing_stored(self):
        nothing = {"document_count": 0, "material_count": 0, "documents": []}
        self.backend({("GET", "/ground-truth"): (200, nothing)})
        card = self.ground_truth_card()
        self.assertIn("Benchmarks are unavailable", card)
        self.assertNotIn("ground_truth_delete", card)
        self.assertNotIn(reverse("ground_truth_file"), card)
        self.assertIn("ground_truth_import", card)

    def test_the_ground_truth_card_links_both_downloads(self):
        self.backend()
        card = self.ground_truth_card()
        for file_format, label in (("csv", "Download CSV"), ("xlsx", "Download .xlsx")):
            link = f'href="{reverse("ground_truth_file")}?format={file_format}">{label}</a>'
            self.assertIn(link, card)

    def test_a_ground_truth_download_passes_through_with_its_file_name(self):
        sent = httpx.Response(
            200,
            content=b"PK\x03\x04sheet",
            headers={
                "content-type": "application/x-sheet",
                "content-disposition": 'attachment; filename="ground_truth.xlsx"',
            },
        )
        self.backend({("GET", "/ground-truth/file"): (200, sent)})
        response = self.client.get(reverse("ground_truth_file"), {"format": "xlsx"})
        self.assertEqual(response.content, b"PK\x03\x04sheet")
        self.assertEqual(response["Content-Type"], "application/x-sheet")
        self.assertIn('filename="ground_truth.xlsx"', response["Content-Disposition"])
        [request] = [kwargs for _, path, kwargs in self.requests if path == "/ground-truth/file"]
        self.assertEqual(request["params"], {"format": "xlsx"})

    def test_a_failed_ground_truth_download_says_why_on_the_page(self):
        gone = (404, {"detail": "There is no Ground Truth to download"})
        self.backend({("GET", "/ground-truth/file"): gone})
        response = self.client.get(reverse("ground_truth_file"), {"format": "csv"}, follow=True)
        self.assertRedirects(response, reverse("documents"))
        self.assertContains(response, "There is no Ground Truth to download")

    def test_the_ground_truth_card_says_why_it_cannot_be_read(self):
        self.backend({("GET", "/ground-truth"): (503, {"detail": "Neo4j cannot be reached"})})
        card = self.ground_truth_card()
        self.assertIn("Neo4j cannot be reached", card)
        self.assertNotIn("Benchmarks are unavailable", card)

    def test_a_ground_truth_import_says_what_it_did(self):
        result = {**IMPORTED, "added": ["10.1/a", "10.1/b"], "skipped": ["10.1/c"]}
        self.backend({("POST", "/ground-truth/import"): (200, result)})
        response = self.import_file()
        self.assertContains(response, "mine.csv imported: 2 Documents added, 1 skipped")
        self.assertContains(response, "0 replaced")
        self.assertNotContains(response, 'class="warning"')
        [sent] = [kwargs for _, path, kwargs in self.requests if path == "/ground-truth/import"]
        self.assertEqual(sent["files"]["file"][:2], ("mine.csv", b"doi,material"))
        self.assertEqual(sent["data"], {"replace": "false"})

    def test_a_ticked_box_replaces_conflicting_documents(self):
        self.backend()
        self.import_file(replace="1")
        [sent] = [kwargs for _, path, kwargs in self.requests if path == "/ground-truth/import"]
        self.assertEqual(sent["data"], {"replace": "true"})

    def test_a_conflict_is_a_warning_with_the_stored_file_and_date_and_how_to_replace(self):
        conflict = {
            "doi": DOI_A,
            "source_file": "first.xlsx",
            "imported_at": "2026-12-10T09:00:00+00:00",
        }
        result = {**IMPORTED, "added": [DOI_B], "conflicts": [conflict]}
        self.backend({("POST", "/ground-truth/import"): (200, result)})
        content = self.import_file().content.decode()
        warning = content.split('<p class="warning">', 1)[1].split("</p>", 1)[0]
        self.assertIn(f"{DOI_A} (from first.xlsx, imported 2026-12-10T09:00:00)", warning)
        self.assertIn("Replace conflicting Documents", warning)
        self.assertIn("1 Document added", content)

    def test_an_import_names_the_rows_left_out_and_the_cells_that_are_no_numbers(self):
        result = {**IMPORTED, "orphan_rows": [2, 3], "unparsed_cell_count": 4}
        self.backend({("POST", "/ground-truth/import"): (200, result)})
        response = self.import_file()
        self.assertContains(response, "Rows above the first DOI were left out: 2, 3.")
        self.assertContains(response, "4 cells are not numbers")

    def test_a_refused_ground_truth_file_shows_the_reason(self):
        refused = (400, {"detail": "mine.csv: missing column 'doi'"})
        self.backend({("POST", "/ground-truth/import"): refused})
        response = self.import_file()
        self.assertContains(response, "Ground Truth not imported")
        self.assertContains(response, "missing column")
        self.assertNotContains(response, "Documents added")

    def test_an_import_without_a_file_is_not_sent(self):
        self.backend()
        response = self.client.post(
            reverse("documents"), {"action": "ground_truth_import"}, follow=True
        )
        self.assertContains(response, "Choose a Ground Truth file")
        self.assertNotIn("/ground-truth/import", [path for _, path, _ in self.calls])

    def deleted(self):
        return [path for method, path, _ in self.calls if method == "DELETE"]

    def test_delete_one_documents_ground_truth(self):
        self.backend()
        response = self.client.post(
            reverse("documents"), {"action": "ground_truth_delete", "doi": NO_PDF}, follow=True
        )
        self.assertContains(response, f"Ground Truth of {NO_PDF} deleted")
        self.assertEqual(self.deleted(), [f"/ground-truth/{NO_PDF}"])

    def test_delete_without_a_doi_deletes_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("documents"), {"action": "ground_truth_delete", "doi": " "}, follow=True
        )
        self.assertContains(response, "No Document given")
        self.assertEqual(self.deleted(), [])

    def test_a_doi_with_dot_segments_stays_on_the_ground_truth_route(self):
        # An HTTP client resolves a plain `..`, and the request would delete a Document.
        doi = "10.1000/../../documents/10.1039/victim"
        path = "/ground-truth/10.1000/%2E%2E/%2E%2E/documents/10.1039/victim"
        self.backend({("DELETE", path): (400, {"detail": "not a DOI"})})
        response = self.client.post(
            reverse("documents"), {"action": "ground_truth_delete", "doi": doi}, follow=True
        )
        self.assertContains(response, "not a DOI")
        self.assertEqual(self.deleted(), [path])

    def test_delete_the_whole_ground_truth(self):
        self.backend()
        response = self.client.post(
            reverse("documents"), {"action": "ground_truth_delete_all"}, follow=True
        )
        self.assertContains(response, "Ground Truth of 2 Documents deleted")
        self.assertContains(response, "Property Findings are kept")
        self.assertEqual(self.deleted(), ["/ground-truth"])

    def test_a_failed_ground_truth_delete_shows_the_reason(self):
        gone = (404, {"detail": "No Ground Truth there"})
        self.backend(
            {("DELETE", "/ground-truth"): gone, ("DELETE", f"/ground-truth/{NO_PDF}"): gone}
        )
        for form in (
            {"action": "ground_truth_delete_all"},
            {"action": "ground_truth_delete", "doi": NO_PDF},
        ):
            with self.subTest(form["action"]):
                response = self.client.post(reverse("documents"), form, follow=True)
                self.assertContains(response, "No Ground Truth there")
                self.assertNotContains(response, "Findings are kept.</p>")

    def test_rendition_page_shows_markdown(self):
        self.backend()
        response = self.client.get(reverse("rendition", args=["ocr", DOI_A]))
        self.assertContains(response, "## Page 1")


class PipelinePayloadTest(SimpleTestCase):
    def test_defaults_when_nothing_ticked(self):
        payload = analysis_views.pipeline_payload(QueryDict(""))
        self.assertEqual(payload["methods"], ["prompted", "retrieval"])
        self.assertEqual(payload["renditions"], ["ocr"])
        self.assertEqual(len(payload["properties"]), 4)
        self.assertFalse(payload["benchmark"])
        self.assertNotIn("dois", payload)
        self.assertNotIn("model", payload)
        json.dumps(payload)


def fake_backend(handler):
    """Every httpx.Client the UI opens answers through handler."""
    real_client = httpx.Client

    def client(timeout=None):
        return real_client(transport=httpx.MockTransport(handler), timeout=timeout)

    return patch.object(httpx, "Client", client)


def backend_row(
    name, state="up", profile=None, detail="HTTP 200", version=None, url="http://svc/health"
):
    return {
        "name": name,
        "url": url,
        "profile": profile,
        "state": state,
        "detail": detail,
        "version": version,
    }


def backend_answers(services=None, llm_status=None, fail=None):
    """A backend whose /services/health and /llm/status answer with these payloads; fail,
    given, answers /services/health instead. Any other request is the UI probing itself."""
    if services is None:
        services = [backend_row(name, profile=profile) for name, profile in health.BACKEND_SERVICES]

    def handler(request):
        if request.url.path == "/services/health":
            if fail is not None:
                return fail(request)
            return httpx.Response(200, json={"services": services})
        if request.url.path == "/llm/status":
            return httpx.Response(200, json=llm_status or {"providers": {}, "models": {}})
        raise AssertionError(f"UI probed {request.url} itself")

    return handler


BACKEND_SERVICES = [
    backend_row("Backend API", detail="Serving this request", version="9.8.7", url=None),
    backend_row("Neo4j Knowledge Graph", version="5.26.0"),
    backend_row("Embedding Server (llama.cpp)", state="unreachable", detail="refused"),
    backend_row(
        "Chat LLM (llama.cpp)", state="loading", profile="llamacpp", detail="Loading model"
    ),
    backend_row("OCR Server (llama.cpp)", profile="ocr", version="b6123"),
    backend_row(
        "Ollama",
        state="not running",
        profile="ollama",
        detail="Optional; start with --profile ollama",
    ),
    backend_row("Chat LLM (Strata)", profile="strata"),
    backend_row("Langfuse (tracing)", profile="langfuse", version="3.2.1"),
]


class MonitorServiceHealthTest(SimpleTestCase):
    """The Monitor page's Service Health card shows what the backend's GET /services/health
    returns."""

    def services_card(self, services=BACKEND_SERVICES, fail=None):
        with fake_backend(backend_answers(services, fail=fail)):
            return self.client.get(reverse("monitor_services"))

    def test_shows_the_backends_rows_and_the_ui_row(self):
        response = self.services_card()
        services = response.context["services"]
        self.assertEqual(
            [s.name for s in services],
            ["DARC-EL UI", *[row["name"] for row in BACKEND_SERVICES]],
        )
        rows = {s.name: s for s in services}
        self.assertEqual(rows["Neo4j Knowledge Graph"].version, "5.26.0")
        self.assertEqual(rows["Chat LLM (llama.cpp)"].badge, "status-warn")
        self.assertEqual(rows["Embedding Server (llama.cpp)"].badge, "status-fail")
        self.assertContains(response, "profile: llamacpp")
        self.assertContains(response, "Optional; start with --profile ollama")
        # UI, Backend API, Neo4j, OCR, Strata, Langfuse
        self.assertContains(response, "6 / 9 up")

    def test_backend_unreachable_leaves_the_other_services_unknown(self):
        def refused(request):
            raise httpx.ConnectError("Connection refused", request=request)

        def timeout(request):
            raise httpx.ReadTimeout("timed out", request=request)

        failures = {
            "connection error": (refused, "Connection refused"),
            "timeout": (timeout, "timed out"),
            "non-2xx": (lambda request: httpx.Response(502, text="bad gateway"), "502"),
            "bad json": (lambda request: httpx.Response(200, text="<html>"), None),
            "wrong shape": (lambda request: httpx.Response(200, json={"rows": []}), None),
        }
        for label, (fail, error) in failures.items():
            with self.subTest(label):
                response = self.services_card(fail=fail)
                rows = {s.name: s for s in response.context["services"]}
                self.assertEqual(len(rows), 9)
                self.assertEqual(rows["DARC-EL UI"].state, "up")
                backend = rows["Backend API"]
                self.assertEqual(backend.state, "unreachable")
                self.assertEqual(backend.badge, "status-fail")
                self.assertTrue(backend.detail)
                if error:
                    self.assertIn(error, backend.detail)
                others = [s for s in rows.values() if s.name not in ("DARC-EL UI", "Backend API")]
                self.assertEqual(len(others), 7)
                for other in others:
                    self.assertEqual(
                        (other.state, other.detail, other.version, other.badge),
                        ("unknown", "Backend unreachable", None, "status-warn"),
                    )
                self.assertEqual(rows["Ollama"].profile, "ollama")
                self.assertContains(response, "1 / 9 up")


class DocumentServiceHealthTest(SimpleTestCase):
    """The Documents page blocks its actions on the backend's Service Health rows."""

    def service_health(self, fail=None):
        with fake_backend(backend_answers(BACKEND_SERVICES, fail=fail)):
            return document_views._service_health()

    def test_takes_ocr_embedding_and_neo4j_rows_by_name(self):
        result = self.service_health()
        self.assertEqual(
            {key: service.name for key, service in result.items()},
            {
                "ocr": "OCR Server (llama.cpp)",
                "embed": "Embedding Server (llama.cpp)",
                "neo4j": "Neo4j Knowledge Graph",
            },
        )
        self.assertIsNone(document_views._unavailable(result, "ocr"))
        self.assertEqual(
            document_views._unavailable(result, "embed"),
            "Embedding Server (llama.cpp) is unreachable: refused",
        )

    def test_backend_unreachable_blocks_extraction_and_indexing(self):
        def refused(request):
            raise httpx.ConnectError("refused", request=request)

        result = self.service_health(fail=refused)
        for key in ("ocr", "embed", "neo4j"):
            unavailable = document_views._unavailable(result, key) or ""
            self.assertIn("is unknown: Backend unreachable", unavailable)


class EntryPageTest(SimpleTestCase):
    """The entry page explains the project and how to get from a PDF to a result."""

    def entry_page(self):
        """The page, with the backend paths it asked for in `asked`."""
        self.asked = []

        def recording(request):
            self.asked.append(request.url.path)
            return httpx.Response(200, json={})

        with fake_backend(recording):
            return self.client.get("/")

    def content(self):
        """The page below the menu, which every page has."""
        return self.entry_page().content.decode().split("</nav>", 1)[1]

    def test_the_content_links_to_every_page(self):
        content = self.content()
        for path in ("/document/", "/analysis/", "/prompts/", "/models/", "/monitor/"):
            with self.subTest(path):
                self.assertIn(f'<a href="{path}">', content)

    def test_only_the_monitor_page_shows_the_backend_url(self):
        with override_settings(BACKEND_BASE_URL="http://backend.example:8000"):
            self.assertNotContains(self.entry_page(), "backend.example")
            self.assertContains(self.client.get("/monitor/"), "http://backend.example:8000")

    def test_the_author_and_source_code_links_open_in_a_new_tab(self):
        response = self.entry_page()
        for url, text in (
            ("https://orcid.org/0009-0003-5145-2197", "0009-0003-5145-2197"),
            ("https://github.com/rolandramp/darc-el", "github.com/rolandramp/darc-el"),
        ):
            with self.subTest(url):
                self.assertContains(
                    response,
                    f'<a href="{url}" target="_blank" rel="noopener">{text}</a>',
                    html=True,
                )

    def test_the_page_opens_without_asking_the_backend(self):
        response = self.entry_page()
        self.assertEqual(self.asked, [])
        self.assertContains(response, "At a glance")
        self.assertContains(response, f'data-card="{reverse("home_numbers")}"')


class EntryPageNumbersTest(SimpleTestCase):
    """The "At a glance" card of the entry page, which is loaded after the page has opened."""

    DOCUMENTS = {
        "documents": [
            {"doi": "10.1/a", "in_ground_truth": True},
            {"doi": "10.1/b", "in_ground_truth": False},
            {"doi": "10.1/c", "in_ground_truth": True},
        ],
        "count": 3,
    }
    RUNS = {
        "runs": [
            {"id": f"r{number}", "state": state}
            for number, state in enumerate(
                [
                    "completed",
                    "running",
                    "failed",
                    "completed",
                    "cancelled",
                    "completed",
                    "completed",
                ]
            )
        ],
        "count": 7,
    }

    # What the card shows of DOCUMENTS and RUNS.
    ALL_SHOWN = {
        "Documents": "3",
        "Ground Truth Documents": "2",
        "Completed Analysis Runs": "4",
    }

    def numbers(self, documents=DOCUMENTS, runs=RUNS, before_answer=lambda request: None):
        """{label: shown value} of the card. A payload that is an int is a failure with that
        status; `before_answer` sees each request first. The backend paths asked for are in
        `asked`."""
        self.asked = []
        answers = {"/documents": documents, "/analysis/runs": runs}

        def handler(request):
            self.asked.append(request.url.path)
            before_answer(request)
            answer = answers[request.url.path]
            if isinstance(answer, int):
                return httpx.Response(answer, json={"detail": f"{request.url.path} is broken"})
            return httpx.Response(200, json=answer)

        with fake_backend(handler):
            response = self.client.get(reverse("home_numbers"))
        self.assertEqual(response.status_code, 200)
        shown = re.findall(
            r'<span class="kv-key">(.*?)</span>\s*<span class="kv-value">(.*?)</span>\s*</div>',
            response.content.decode(),
            re.DOTALL,
        )
        return {label: " ".join(strip_tags(value).split()) for label, value in shown}

    def test_counts_documents_ground_truth_documents_and_completed_runs(self):
        self.assertEqual(self.numbers(), self.ALL_SHOWN)
        self.assertCountEqual(self.asked, ["/documents", "/analysis/runs"])

    def test_without_the_documents_the_run_count_is_still_shown(self):
        numbers = self.numbers(documents=500)
        for label in ("Documents", "Ground Truth Documents"):
            with self.subTest(label):
                self.assertRegex(numbers[label], "^unavailable: .*/documents is broken")
        self.assertEqual(numbers["Completed Analysis Runs"], "4")

    def test_without_the_runs_the_document_numbers_are_still_shown(self):
        numbers = self.numbers(runs=502)
        self.assertRegex(
            numbers["Completed Analysis Runs"], "^unavailable: .*/analysis/runs is broken"
        )
        self.assertEqual((numbers["Documents"], numbers["Ground Truth Documents"]), ("3", "2"))

    def test_neither_request_waits_for_the_other(self):
        # The barrier breaks, so every number is unavailable, when only one request is under way.
        both_asked = threading.Barrier(2, timeout=5)
        numbers = self.numbers(before_answer=lambda request: both_asked.wait())
        self.assertEqual(numbers, self.ALL_SHOWN)

    def test_waits_until_the_backend_has_given_up_on_neo4j(self):
        # Without Neo4j the backend still lists the Documents, once the driver's retries have
        # ended: usually after about 40 s, at most about 70 s when each attempt fails at once.
        def slow(request):
            if request.extensions["timeout"]["read"] < 70:
                raise httpx.ReadTimeout("timed out", request=request)

        self.assertEqual(self.numbers(before_answer=slow), self.ALL_SHOWN)

    def test_an_empty_corpus_and_no_completed_runs_are_zero(self):
        runs = {"runs": [{"id": "r1", "state": "running"}], "count": 1}
        self.assertEqual(
            self.numbers(documents={"documents": [], "count": 0}, runs=runs),
            {"Documents": "0", "Ground Truth Documents": "0", "Completed Analysis Runs": "0"},
        )


class MonitorPageTest(SimpleTestCase):
    """The page opens at once; its two cards are loaded after it, each from its own URL."""

    def get(self, handler, name):
        """The page or card called `name`, with the backend paths it asked for in `asked`."""
        self.asked = []

        def recording(request):
            self.asked.append(request.url.path)
            return handler(request)

        with fake_backend(recording):
            return self.client.get(reverse(name))

    def monitor_page(self, handler):
        return self.get(handler, "monitor")

    def test_the_page_opens_without_waiting_for_the_backend(self):
        # A service that is not running can take seconds to answer.
        response = self.monitor_page(backend_answers())
        self.assertEqual(self.asked, [])
        self.assertContains(response, "Service Health")
        self.assertContains(response, "Model Registry")
        self.assertContains(response, f'data-card="{reverse("monitor_services")}"')
        self.assertContains(response, f'data-card="{reverse("monitor_models")}"')

    def test_each_card_asks_only_for_what_it_shows(self):
        for name, path in (
            ("monitor_services", "/services/health"),
            ("monitor_models", "/llm/status"),
        ):
            with self.subTest(name):
                response = self.get(backend_answers(), name)
                self.assertEqual(self.asked, [path])
                self.assertNotContains(response, "<html")  # goes inside the page

    def test_the_model_registry_card_says_why_it_has_no_status(self):
        def refused(request):
            raise httpx.ConnectError("Connection refused", request=request)

        response = self.get(refused, "monitor_models")
        self.assertContains(response, '<p class="error">Connection refused</p>', html=True)

    def test_monitor_page_links_to_langfuse_ui(self):
        with override_settings(LANGFUSE_UI_URL="http://langfuse.example:3000"):
            response = self.monitor_page(backend_answers())
        self.assertContains(
            response,
            '<a href="http://langfuse.example:3000" target="_blank" rel="noopener">Open Langfuse</a>',
            html=True,
        )


def started_settings(*command: str, **env: str) -> dict[str, Any]:
    """The settings of a UI that `command` starts with `env` set, whatever the root .env holds."""
    with (
        patch.dict(os.environ, env),
        patch("dotenv.load_dotenv"),
        patch("sys.argv", list(command)),
    ):
        for name in {"DJANGO_SECRET_KEY", "DJANGO_DEBUG"} - env.keys():
            os.environ.pop(name, None)
        return runpy.run_path(str(settings.BASE_DIR / "darc_el_ui" / "settings.py"))


class SecretKeyTest(SimpleTestCase):
    def secret_key(self, **env: str) -> str:
        return started_settings("gunicorn", **env)["SECRET_KEY"]

    def test_the_key_comes_from_the_environment(self):
        self.assertEqual(self.secret_key(DJANGO_SECRET_KEY="my-own-key"), "my-own-key")

    def test_without_a_key_every_start_gets_another_random_one(self):
        for env in ({}, {"DJANGO_SECRET_KEY": ""}):
            with self.subTest(env=env):
                first, second = self.secret_key(**env), self.secret_key(**env)
                self.assertGreaterEqual(len(first), 50)
                self.assertNotEqual(first, second)


class VersionDisplayTest(SimpleTestCase):
    def services_card(self, handler):
        with fake_backend(handler):
            return self.client.get(reverse("monitor_services"))

    def test_ui_row_is_up_with_ui_version(self):
        response = self.services_card(backend_answers())
        ui = next(s for s in response.context["services"] if s.name == health.ui_health().name)
        self.assertEqual((ui.state, ui.badge, ui.version), ("up", "status-ok", settings.UI_VERSION))
        self.assertRegex(settings.UI_VERSION, r"^\d+\.\d+\.\d+")
        self.assertContains(response, "9 / 9 up")

    def test_versions_appear_only_in_the_service_table(self):
        services = [backend_row(name, profile=profile) for name, profile in health.BACKEND_SERVICES]
        services[0] = backend_row("Backend API", version="9.8.7", url=None)
        response = self.services_card(backend_answers(services))
        self.assertNotContains(response, "UI version")
        self.assertNotContains(response, "Backend version")
        self.assertContains(response, "9.8.7", count=1)
        self.assertContains(response, settings.UI_VERSION, count=1)

    def test_ui_row_stays_up_when_the_backend_is_unreachable(self):
        def handler(request):
            raise httpx.ConnectError("refused", request=request)

        response = self.services_card(handler)
        self.assertContains(response, "1 / 9 up")


PROMPT_SET = {
    "property": "stability",
    "version": 1,
    "instructions": "Report how long the catalyst keeps its performance.",
    "examples": [
        {
            "source_doi": None,
            "text": "The electrode ran for 100 h at 10 mA cm-2.",
            "answer": {
                "reported": True,
                "values": [
                    {
                        "quantity": "duration_h",
                        "value": 100.0,
                        "unit": "h",
                        "material": "NiFe",
                        "conditions": "10 mA cm-2",
                        "evidence": "ran for 100 h",
                    }
                ],
                "statement": None,
                "statement_evidence": None,
                "assessment": None,
            },
        }
    ],
    "retrieval_queries": ["stability test hours"],
}
# The latest Prompt Set Version of stability, as GET /prompt-sets/stability answers it.
PROMPT_VERSION = {
    "property": "stability",
    "number": 3,
    "tag": "v3+ccc",
    "fingerprint": "ccc",
    "created_at": "2026-12-19T14:05:00+00:00",
    "note": "tighter wording",
    "text": "# notes\nproperty: stability\n",
    "prompt_set": PROMPT_SET,
}
OLD_VERSION = PROMPT_VERSION | {
    "number": 1,
    "tag": "v1+aaa",
    "fingerprint": "aaa",
    "created_at": "2026-12-01T09:00:00+00:00",
    "note": "seeded from config/prompts",
    "text": "# old wording\nproperty: stability\n",
}
HISTORY = {
    "property": "stability",
    "versions": [
        {
            k: PROMPT_VERSION[k]
            for k in ("property", "number", "tag", "fingerprint", "created_at", "note")
        },
        {
            "property": "stability",
            "number": 2,
            "tag": "v2+bbb",
            "fingerprint": "bbb",
            "created_at": "2026-12-10T11:30:00+00:00",
            "note": None,
        },
        {
            k: OLD_VERSION[k]
            for k in ("property", "number", "tag", "fingerprint", "created_at", "note")
        },
    ],
}
NEO4J_DOWN = (503, {"detail": "Neo4j cannot be reached: connection refused"})


def yaml_response(body: bytes, file_name: str, content_type: str) -> httpx.Response:
    return httpx.Response(
        200,
        content=body,
        headers={
            "content-type": content_type,
            "content-disposition": f'attachment; filename="{file_name}"',
        },
    )


class DocumentPdfTest(SimpleTestCase):
    """The PDF as the UI passes it on, into the frame of the page beside the Ground Truth."""

    def pdf(self, handler, doi=DOI_A):
        self.asked = []

        def answer(request):
            self.asked.append(request.url.raw_path.decode())
            return handler(request)

        with fake_backend(answer):
            return self.client.get(reverse("document_pdf", args=[doi]))

    def refused(self, status, detail):
        return self.pdf(lambda request: httpx.Response(status, json={"detail": detail}))

    def test_the_pdf_is_passed_on_under_its_name_for_the_uis_own_pages_to_frame(self):
        headers = {
            "content-type": "application/octet-stream",
            "content-disposition": 'inline; filename="10.1002_adfm.202107862.pdf"',
        }
        response = self.pdf(lambda request: httpx.Response(200, content=b"%PDF-1", headers=headers))
        self.assertEqual((response.status_code, response.content), (200, b"%PDF-1"))
        self.assertEqual(self.asked, [f"/documents/{DOI_A}/pdf"])
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertEqual(response["Content-Disposition"], headers["content-disposition"])
        self.assertEqual(response["X-Frame-Options"], "SAMEORIGIN")

    def test_a_browser_never_keeps_the_pdf_of_a_replaced_document(self):
        headers = {"cache-control": "max-age=600"}
        response = self.pdf(lambda request: httpx.Response(200, content=b"%PDF-1", headers=headers))
        self.assertEqual(response["Cache-Control"], "no-cache")

    def test_a_doi_cannot_lead_to_another_backend_route(self):
        self.pdf(lambda request: httpx.Response(200, content=b"%PDF-1"), doi="10.1/../a?b#c")
        self.assertEqual(self.asked, ["/documents/10.1/%2E%2E/a%3Fb%23c/pdf"])

    def test_without_a_pdf_the_frame_says_so(self):
        response = self.refused(404, "No Document 10.1/x")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.content.decode(), "No PDF for this Document")
        self.assertEqual(response["Content-Type"], "text/plain; charset=utf-8")
        self.assertEqual(response["X-Frame-Options"], "SAMEORIGIN")

    def test_another_refusal_is_readable_text_with_the_backends_status(self):
        response = self.refused(400, "not a DOI: '<b>x</b>'")
        self.assertEqual(response.status_code, 400)
        self.assertIn("not a DOI: '<b>x</b>'", response.content.decode())
        self.assertEqual(response["Content-Type"], "text/plain; charset=utf-8")

    def test_an_unreachable_backend_is_a_502_with_the_reason(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        response = self.pdf(refuse)
        self.assertEqual(response.status_code, 502)
        self.assertIn("connection refused", response.content.decode())


def material(name, values=None, unparsed=None, economic_viability=None):
    return {
        "material": name,
        "values": values or {},
        "unparsed": unparsed or {},
        "economic_viability": economic_viability,
    }


class GroundTruthValuesTest(SimpleTestCase):
    """The part with the stored values, which the page's script loads."""

    ALL = ["overpotential", "activation_energy", "stability", "economic_viability"]

    def values(self, handler):
        self.asked = []

        def answer(request):
            self.asked.append(request.url.path)
            return handler(request)

        with fake_backend(answer):
            response = self.client.get(reverse("ground_truth_values", args=[DOI_A]))
        # The page's script shows any other status as "Could not load this".
        self.assertEqual(response.status_code, 200)
        return response.content.decode()

    def stored(self, *materials, covered=ALL):
        document = {
            "doi": DOI_A,
            "material_count": len(materials),
            "covered_properties": covered,
            "source_file": "first.xlsx",
            "imported_at": "2026-12-10T09:00:00.123456+00:00",
            "materials": list(materials),
        }
        return self.values(lambda request: httpx.Response(200, json=document))

    def table(self, html):
        """The table's texts, row by row, the headings first."""
        return [
            [
                " ".join(strip_tags(cell).split())
                for cell in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.DOTALL)
            ]
            for row in re.findall(r"<tr>(.*?)</tr>", html, re.DOTALL)
        ]

    def test_one_row_per_material_in_stored_order(self):
        full = {
            "overpotential_mV": 310.0,
            "activation_energy_kJ_mol": 42.25,
            "duration_h": 100.0,
            "cycles": 1234567.0,
            "performance_loss_pct": 0.5,
            "catalyst_loss_pct": 0.0,
        }
        html = self.stored(material("S-FeCo", full, None, "cheap"), material("Ag", full))
        self.assertEqual(self.asked, [f"/ground-truth/{DOI_A}"])
        self.assertEqual(
            self.table(html),
            [
                [
                    "Material",
                    "Overpotential (mV)",
                    "Activation Energy (kJ/mol)",
                    "Stability (h)",
                    "Stability (cycles)",
                    "Performance loss (%)",
                    "Catalyst loss (%)",
                    "Economic Viability",
                ],
                ["S-FeCo", "310", "42.25", "100", "1234567", "0.5", "0", "cheap"],
                ["Ag", "310", "42.25", "100", "1234567", "0.5", "0", "-"],
            ],
        )

    def test_says_where_the_values_come_from(self):
        text = " ".join(strip_tags(self.stored(material("A"), material("B"))).split())
        self.assertIn("first.xlsx", text)
        self.assertIn("2026-12-10T09:00:00 ", text)
        self.assertIn("2 materials", text)

    def test_a_property_not_assessed_is_told_apart_from_a_value_not_reported(self):
        html = self.stored(
            material("Pt", {"duration_h": 5.0}), covered=["stability", "economic_viability"]
        )
        headings, row = self.table(html)
        self.assertEqual(
            [heading.endswith("not assessed") for heading in headings],
            [False, True, True, False, False, False, False, False],
        )
        self.assertEqual(row, ["Pt", "", "", "5", "-", "-", "-", "-"])

    def test_an_entry_that_is_not_a_number_keeps_its_text_and_is_marked(self):
        html = self.stored(material("Pt", None, {"overpotential_mV": "~300"}))
        self.assertEqual(self.table(html)[1][1], "~300 not a number")

    def test_a_material_without_a_name_says_so(self):
        self.assertEqual(self.table(self.stored(material(None)))[1][0], "(no name)")

    def test_stored_text_is_escaped(self):
        html = self.stored(material("<i>M", None, {"cycles": "<i>U"}, "<i>E"))
        self.assertNotIn("<i>", html)
        for text in ("&lt;i&gt;M", "&lt;i&gt;U", "&lt;i&gt;E"):
            self.assertIn(text, html)

    def test_a_document_without_ground_truth_is_no_error(self):
        html = self.values(lambda request: httpx.Response(404, json={"detail": "none for it"}))
        self.assertIn("No Ground Truth for this Document", html)
        self.assertNotIn('class="error"', html)

    def test_a_failure_shows_the_backends_own_reason(self):
        for status in (502, 503):
            with self.subTest(status):
                detail = "Neo4j cannot be reached: <refused>"
                html = self.values(
                    lambda request, status=status: httpx.Response(status, json={"detail": detail})
                )
                self.assertIn('class="error"', html)
                self.assertIn("Neo4j cannot be reached: &lt;refused&gt;", html)
                self.assertNotIn("Prompt Sets", html)
                self.assertNotIn("No Ground Truth for this Document", html)

    def test_waits_until_the_backend_has_given_up_on_neo4j(self):
        def slow(request):
            if request.extensions["timeout"]["read"] < 60:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(503, json={"detail": "Neo4j cannot be reached"})

        self.assertIn("Neo4j cannot be reached", self.values(slow))

    def test_an_unreachable_backend_is_an_error(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        html = self.values(refuse)
        self.assertIn('class="error"', html)
        self.assertIn("connection refused", html)


class DocumentTextTest(SimpleTestCase):
    """The part with one Rendition's text, which the page's script loads when it is picked."""

    def text(self, handler, rendition="ocr", doi=DOI_A):
        self.asked = []

        def answer(request):
            self.asked.append(request.url.raw_path.decode())
            return handler(request)

        with fake_backend(answer):
            return self.client.get(f"/document/text/{rendition}/{quote(doi)}")

    def test_the_stored_text_with_its_frontmatter_and_its_html_as_text(self):
        stored = '---\nmethod: "ocr"\n---\n\n## Page 1\n<table><td>\u03b7 & $x$</table>\n<img src="a.png">\n'
        response = self.text(lambda request: httpx.Response(200, text=stored))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.asked, [f"/documents/{DOI_A}/renditions/ocr"])
        html = response.content.decode()
        self.assertNotIn("<table", html)
        self.assertNotIn("<img", html)
        self.assertIn(stored, unescape(strip_tags(html)))

    def test_a_nul_shows_as_a_visible_mark_and_the_rest_stays_as_stored(self):
        stored = "reached \0 167 \ufffd\t\x1f V\0\0\n"
        html = self.text(lambda request: httpx.Response(200, text=stored)).content.decode()
        self.assertIn("reached \u2400 167 \ufffd\t\x1f V\u2400\u2400\n</pre>", html)

    def test_marks_where_each_page_starts_and_nothing_that_only_looks_like_it(self):
        stored = (
            "## Page 1\nsee ## Page 7\n## Page 5 of the supplement\n### Page 6\n"
            "## Page 5  \r\n\r\nfive\n## Page 012"
        )
        html = self.text(lambda request: httpx.Response(200, text=stored)).content.decode()
        marks = re.findall(r'<span data-page="([^"]*)">(.*?)</span>', html, re.DOTALL)
        self.assertEqual(
            marks,
            [("1", "## Page 1"), ("5", "## Page 5"), ("12", "## Page 012")],
        )
        self.assertIn(
            f'<pre class="markdown-source">\n{stored}</pre>', re.sub("</?span[^>]*>", "", html)
        )

    def test_an_unknown_rendition_is_a_404_that_the_backend_is_not_asked_for(self):
        response = self.text(lambda request: httpx.Response(200, text="x"), rendition="docx")
        self.assertEqual((response.status_code, self.asked), (404, []))

    def test_a_missing_rendition_is_named_and_is_no_error(self):
        response = self.text(
            lambda request: httpx.Response(404, json={"detail": "none for it"}), "ocr_figures"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode()
        self.assertIn("No OCR with figures Rendition for this Document", html)
        self.assertNotIn('class="error"', html)
        self.assertNotIn("<pre", html)

    def test_a_failure_shows_the_backends_own_reason_and_no_text(self):
        for status in (500, 503):
            with self.subTest(status):
                response = self.text(
                    lambda request, status=status: httpx.Response(
                        status, json={"detail": "cannot read <file>"}
                    )
                )
                self.assertEqual(response.status_code, 200)
                html = response.content.decode()
                self.assertIn('class="error"', html)
                self.assertIn("cannot read &lt;file&gt;", html)
                self.assertNotIn("Prompt Sets", html)
                self.assertNotIn("<pre", html)

    def test_an_unreachable_backend_is_an_error(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        html = self.text(refuse).content.decode()
        self.assertIn('class="error"', html)
        self.assertIn("connection refused", html)

    def test_a_doi_cannot_lead_to_another_backend_route(self):
        self.text(lambda request: httpx.Response(200, text="x"), doi="10.1/../a?b#c")
        self.assertEqual(self.asked, ["/documents/10.1/%2E%2E/a%3Fb%23c/renditions/ocr"])


class ErrorPageTest(SimpleTestCase):
    """The tests run with debug off, as the test runner sets it."""

    def assert_own_page(self, response, status):
        page = response.content.decode()
        self.assertEqual(response.status_code, status)
        self.assertIn(f'<a href="{reverse("home")}" class="btn btn-link">', page)
        for address in re.findall(r'(?:src|href)="(/static/[^"]*)"', page):
            with self.subTest(address=address):
                file = self.client.get(address)
                self.assertEqual(file.status_code, 200)
                file.close()
        self.assertRegex(page, r'<link rel="stylesheet" href="/static/webapp/styles\.css')
        return page

    def test_an_unknown_address_shows_the_own_page(self):
        page = self.assert_own_page(self.client.get("/no/such-page/"), 404)
        self.assertIn("Page not found", page)

    def test_a_missing_page_does_not_show_the_reason_from_the_code(self):
        page = self.assert_own_page(self.client.get("/prompts/no-such-property/"), 404)
        self.assertNotIn("unknown Property", page)

    def test_a_form_without_a_csrf_cookie_shows_the_own_page(self):
        # assertLogs keeps the refusal out of the test output.
        with self.assertLogs("django.security.csrf", "WARNING"):
            response = Client(enforce_csrf_checks=True).post(reverse("prompts"))
        page = self.assert_own_page(response, 403)
        self.assertIn("The form was not sent", page)
        self.assertNotIn("CSRF", page)
        self.assertIn("If this keeps happening", page)

    def crash(self, target, error):
        """The entry page's answer when `target` raises `error`."""
        self.client.raise_request_exception = False
        # assertLogs also keeps the traceback out of the test output.
        with patch(target, side_effect=error), self.assertLogs("django.request", "ERROR"):
            return self.client.get(reverse("home"))

    def test_a_crash_shows_the_own_page_without_the_exception(self):
        response = self.crash("webapp.views.render", RuntimeError("the crash's own text"))
        page = self.assert_own_page(response, 500)
        self.assertIn("make ui-logs", page)
        self.assertNotIn("the crash", unescape(page))
        self.assertNotIn("RuntimeError", page)

    def test_a_crash_shows_system_details_only_when_debug_is_turned_on(self):
        cases = [({}, False), ({"DJANGO_DEBUG": ""}, False), ({"DJANGO_DEBUG": "true"}, True)]
        for env, details in cases:
            with self.subTest(env=env):
                debug = started_settings("gunicorn", **env)["DEBUG"]
                with override_settings(DEBUG=debug):
                    response = self.crash("webapp.views.render", RuntimeError("the reason"))
                self.assertEqual("RuntimeError" in response.content.decode(), details)

    def test_a_crash_that_breaks_every_other_page_still_shows_the_own_page(self):
        response = self.crash("django.contrib.staticfiles.finders.find", OSError("disk"))
        self.assert_own_page(response, 500)


class ErrorLogTest(SimpleTestCase):
    def console(
        self, debug: bool, address: str, status: int, method: str = "get", **request: Any
    ) -> str:
        """What the UI writes to the console for a request to `address`, while the entry page crashes."""
        self.addCleanup(configure_logging, settings.LOGGING_CONFIG, settings.LOGGING)
        self.client.raise_request_exception = False
        crash = patch("webapp.views.render", side_effect=RuntimeError("the crash's own text"))
        with redirect_stderr(StringIO()) as console, override_settings(DEBUG=debug), crash:
            # The log handlers keep the console they find when they are made.
            configure_logging(settings.LOGGING_CONFIG, settings.LOGGING)
            response = getattr(self.client, method)(address, **request)
            self.assertEqual(response.status_code, status)
        return console.getvalue()

    def test_a_crash_is_logged_once_with_its_traceback(self):
        for debug in (False, True):
            with self.subTest(debug=debug):
                console = self.console(debug, reverse("home"), 500)
                self.assertEqual(console.count("Traceback (most recent call last)"), 1, console)
                self.assertEqual(console.count("RuntimeError: the crash's own text"), 1, console)

    def test_with_debug_off_an_unknown_address_is_not_logged_as_an_error(self):
        self.assertEqual(self.console(False, "/no/such-page/", 404), "")

    def test_a_refused_form_is_logged_once_with_the_reason(self):
        self.client = Client(enforce_csrf_checks=True)
        for debug in (False, True):
            with self.subTest(debug=debug):
                console = self.console(debug, reverse("prompts"), 403, method="post")
                self.assertEqual(console.count("CSRF cookie not set"), 1, console)

    def test_with_debug_off_a_bad_host_is_logged_as_one_line_with_the_reason(self):
        console = self.console(False, reverse("home"), 400, headers={"host": "bad host"})
        self.assertEqual(len(console.splitlines()), 1, console)
        self.assertIn("Invalid HTTP_HOST header: 'bad host'", console)

    def test_an_unreadable_upload_is_logged_once_with_the_reason(self):
        self.client = Client(enforce_csrf_checks=True)
        self.client.cookies["csrftoken"] = "a" * 32
        upload = {"data": b"x", "content_type": "multipart/form-data"}  # no boundary
        for debug in (False, True):
            with self.subTest(debug=debug):
                console = self.console(debug, reverse("prompts"), 400, method="post", **upload)
                self.assertEqual(console.count("Unable to parse request body"), 1, console)
                if not debug:
                    self.assertEqual(len(console.splitlines()), 1, console)

    def test_with_debug_off_a_page_that_answers_400_itself_is_not_logged(self):
        answer = patch("webapp.views.render", return_value=HttpResponseBadRequest())
        self.addCleanup(configure_logging, settings.LOGGING_CONFIG, settings.LOGGING)
        with redirect_stderr(StringIO()) as console, answer:
            configure_logging(settings.LOGGING_CONFIG, settings.LOGGING)
            self.assertEqual(self.client.get(reverse("home")).status_code, 400)
        self.assertEqual(console.getvalue(), "")


class StylesheetTest(SimpleTestCase):
    def address(self, css):
        """The stylesheet's address on a page, when the file holds `css`."""
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "styles.css")
            file.write_text(css, encoding="utf-8")
            with patch("django.contrib.staticfiles.finders.find", return_value=str(file)):
                page = self.client.get(reverse("home")).content.decode()
        return found('<link rel="stylesheet" href="([^"]*)"', page)[1]

    def test_a_changed_stylesheet_gets_another_address_so_no_browser_uses_an_old_copy(self):
        first = self.address("a { color: red }")
        self.assertTrue(first.startswith("/static/webapp/styles.css"), first)
        self.assertEqual(self.address("a { color: red }"), first)
        self.assertNotEqual(self.address("a { color: blue }"), first)

    def debug_off(self, *command: str) -> dict[str, Any]:
        """How a UI that `command` starts with debug off serves its static files."""
        started = started_settings(*command, DJANGO_DEBUG="false")
        names = ("DEBUG", "WHITENOISE_USE_FINDERS", "WHITENOISE_AUTOREFRESH")
        return {name: started[name] for name in names if name in started}

    def test_the_stylesheet_loads_in_the_container_with_debug_off(self):
        with override_settings(**self.debug_off("gunicorn")):
            page = self.client.get(reverse("home")).content.decode()
            response = self.client.get(found('<link rel="stylesheet" href="([^"]*)"', page)[1])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Content-Type"], 'text/css; charset="utf-8"')
        self.assertIn(b".brand-logo", b"".join(response))

    def test_runserver_with_debug_off_shows_an_edited_stylesheet_without_a_restart(self):
        local = self.debug_off("manage.py", "runserver")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "edited.css")
            file.write_text("a { color: red }", encoding="utf-8")
            with override_settings(STATICFILES_DIRS=[folder], **local):
                for css in ("a { color: red }", "a { color: red } b { color: blue }", "a {}"):
                    file.write_text(css, encoding="utf-8")
                    response = self.client.get("/static/edited.css")
                    self.assertEqual(b"".join(response).decode(), css)
                    # A server cuts the file off at this length, or waits for the rest of it.
                    self.assertEqual(response.headers["Content-Length"], str(len(css)))
                    response.close()


class DocumentViewPageTest(SimpleTestCase):
    """The page with the PDF beside the Ground Truth; its parts are routes of their own."""

    def page(self, doi=DOI_A, query=""):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        with fake_backend(refuse):  # the page opens without the backend
            response = self.client.get(reverse("document_view", args=[doi]) + query)
        self.assertEqual(response.status_code, 200)
        return response.content.decode()

    def test_shows_the_doi_the_pdf_and_a_place_for_the_values(self):
        html = self.page()
        self.assertInHTML(f"<h1>{DOI_A}</h1>", html)
        self.assertIn(f'<iframe src="/document/pdf/{DOI_A}#', html)
        self.assertIn(f'data-card="/document/ground-truth/values/{DOI_A}"', html)
        self.assertIn('<a href="/document/">', html)
        self.assertRegex(html, f'<a href="/document/pdf/{DOI_A}"[^>]*>Open PDF alone</a>')

    def test_never_reloads_itself(self):
        self.assertNotIn('http-equiv="refresh"', self.page())

    def test_a_page_number_opens_the_pdf_there(self):
        html = self.page(query="?page=5")
        self.assertRegex(html, f'<iframe src="/document/pdf/{DOI_A}#page=5&amp;')
        self.assertRegex(html, f'<a href="/document/pdf/{DOI_A}#page=5"[^>]*>Open PDF alone</a>')

    def test_the_frame_shows_the_pages_as_wide_as_it_is_without_thumbnails(self):
        for query in ("", "?page=5"):
            with self.subTest(query):
                address = found('<iframe src="([^"]*)"', self.page(query=query))[1]
                options = QueryDict(address.replace("&amp;", "&").partition("#")[2])
                self.assertEqual((options.get("navpanes"), options.get("view")), ("0", "FitH"))

    def test_anything_but_a_positive_whole_number_is_ignored(self):
        for value in ("", "0", "00", "x", "-1", "%2B5", "1.5", "5%0A", "5x", "%D9%A5", '5"'):
            with self.subTest(value):
                self.assertNotIn("#page", self.page(query=f"?page={value}"))

    def test_a_doi_with_special_characters_is_escaped(self):
        html = self.page(doi='10.1/<i>a?b#c"')
        self.assertNotIn("<i>", html)
        self.assertIn('<iframe src="/document/pdf/10.1/%3Ci%3Ea%3Fb%23c%22#', html)


class PromptsBackendTestCase(SimpleTestCase):
    """A backend with the Prompt Set of stability, for the tests of the Prompts pages."""

    def backend(self, overrides=None):
        routes = {
            ("GET", "/prompt-sets"): (
                200,
                {
                    "prompt_sets": [
                        {
                            "property": "stability",
                            "number": 3,
                            "tag": "v3+ccc",
                            "fingerprint": "ccc",
                            "created_at": "2026-12-19T14:05:00+00:00",
                            "note": "tighter wording",
                            "examples": 1,
                            "retrieval_queries": 1,
                            "error": None,
                        },
                        {
                            "property": "overpotential",
                            "number": None,
                            "tag": None,
                            "error": "no Prompt Set for overpotential",
                        },
                    ]
                },
            ),
            ("GET", "/prompt-sets/stability"): (200, PROMPT_VERSION),
            ("GET", "/prompt-sets/stability/versions"): (200, HISTORY),
            ("GET", "/prompt-sets/stability/versions/1"): (200, OLD_VERSION),
            ("PUT", "/prompt-sets/stability"): (
                200,
                PROMPT_VERSION
                | {"number": 4, "tag": "v4+ddd", "created": True, "previous_tag": "v3+ccc"},
            ),
        }
        routes.update(overrides or {})
        self.calls = []
        self.requests = []
        fake = FakeBackend(routes, self.calls, self.requests)
        target = patch.object(analysis_views.httpx, "Client", fake)
        target.start()
        self.addCleanup(target.stop)


class PromptsPageTest(PromptsBackendTestCase):
    def test_list_shows_number_tag_and_time(self):
        self.backend()
        response = self.client.get(reverse("prompts"))
        self.assertContains(response, "v3+ccc")
        self.assertContains(response, "2026-12-19 14:05")
        self.assertContains(response, "tighter wording")
        self.assertContains(response, "Stability")
        self.assertContains(response, "no Prompt Set for overpotential")
        self.assertContains(response, reverse("prompt_set", args=["stability"]))
        self.assertContains(response, reverse("prompt_sets_zip"))
        self.assertContains(response, reverse("prompt_sets_upload"))
        self.assertNotContains(response, "config/prompts")

    def test_view_shows_fields(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "Report how long the catalyst")
        self.assertContains(response, "ran for 100 h")
        self.assertContains(response, "stability test hours")
        self.assertContains(response, "constructed")
        self.assertNotContains(response, "<textarea")

    def test_edit_carries_the_loaded_version_and_a_note(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]) + "?edit=1")
        self.assertContains(response, "<textarea")
        self.assertContains(response, "# notes")
        self.assertContains(response, 'name="base_version" value="3"')
        self.assertContains(response, 'name="note"')
        self.assertNotContains(response, "Raise <code>version</code>")

    def test_save_sends_text_base_version_and_note(self):
        self.backend()
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "new text", "base_version": "3", "note": "shorter"},
            follow=True,
        )
        self.assertIn(
            (
                "PUT",
                "/prompt-sets/stability",
                {"text": "new text", "base_version": 3, "note": "shorter"},
            ),
            self.calls,
        )
        self.assertContains(response, "v3+ccc → v4+ddd")

    def test_save_without_note_sends_none(self):
        self.backend()
        self.client.post(
            reverse("prompt_set", args=["stability"]), {"text": "t", "base_version": "3"}
        )
        self.assertIn(
            ("PUT", "/prompt-sets/stability", {"text": "t", "base_version": 3, "note": None}),
            self.calls,
        )

    def test_unchanged_save_says_nothing_was_created(self):
        self.backend(
            {
                ("PUT", "/prompt-sets/stability"): (
                    200,
                    PROMPT_VERSION | {"created": False, "previous_tag": "v3+ccc"},
                )
            }
        )
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "# notes\nproperty: stability\n", "base_version": "3"},
            follow=True,
        )
        self.assertContains(response, "No change")
        self.assertContains(response, "v3+ccc")

    def test_stale_save_says_a_newer_version_exists(self):
        self.backend(
            {("PUT", "/prompt-sets/stability"): (409, {"detail": "version 4 is newer than 3"})}
        )
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "my edit", "base_version": "3", "note": "why"},
        )
        self.assertContains(response, "my edit")
        self.assertContains(response, "A newer version exists")
        self.assertContains(response, "reload")
        self.assertContains(response, 'name="base_version" value="3"')
        self.assertContains(response, 'value="why"')
        self.assertContains(response, "<code>bbb</code>")  # the history is still shown

    def test_invalid_save_keeps_text_and_shows_why(self):
        self.backend(
            {("PUT", "/prompt-sets/stability"): (400, {"detail": "instructions: field required"})}
        )
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "my edit", "base_version": "3"},
        )
        self.assertContains(response, "my edit")
        self.assertContains(response, "instructions: field required")
        self.assertNotContains(response, "A newer version exists")

    def test_property_without_a_prompt_set_opens_an_empty_editor(self):
        self.backend({("GET", "/prompt-sets/stability"): (404, {"detail": "no Prompt Set"})})
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "<textarea")
        self.assertContains(response, 'name="base_version" value="0"')

    def test_neo4j_down_on_the_list(self):
        self.backend({("GET", "/prompt-sets"): NEO4J_DOWN})
        response = self.client.get(reverse("prompts"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Neo4j is unreachable")
        self.assertNotContains(response, "Traceback")

    def test_neo4j_down_on_a_prompt_set(self):
        self.backend(
            {
                ("GET", "/prompt-sets/stability"): NEO4J_DOWN,
                ("GET", "/prompt-sets/stability/versions"): NEO4J_DOWN,
            }
        )
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Neo4j is unreachable")
        self.assertNotContains(response, "<textarea")

    def test_neo4j_down_on_save_keeps_text(self):
        self.backend({("PUT", "/prompt-sets/stability"): NEO4J_DOWN})
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "my edit", "base_version": "3"},
        )
        self.assertContains(response, "my edit")
        self.assertContains(response, "Neo4j is unreachable")

    def test_history_lists_every_version_with_its_actions(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        content = response.content.decode()
        for number, fingerprint in ((3, "ccc"), (2, "bbb"), (1, "aaa")):
            self.assertIn(f"<code>{fingerprint}</code>", content)
            self.assertIn(reverse("prompt_set_version", args=["stability", number]), content)
            self.assertIn(
                reverse("prompt_set_download", args=["stability"]) + f"?version={number}", content
            )
        self.assertContains(response, "2026-12-10 11:30")
        self.assertContains(response, "seeded from config/prompts")
        # The latest version is live already; the older ones can be restored.
        self.assertNotIn(reverse("prompt_set_restore", args=["stability", 3]), content)
        self.assertIn(reverse("prompt_set_restore", args=["stability", 2]), content)
        self.assertIn(reverse("prompt_set_restore", args=["stability", 1]), content)

    def test_history_error_does_not_hide_the_prompt_set(self):
        self.backend({("GET", "/prompt-sets/stability/versions"): NEO4J_DOWN})
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "Report how long the catalyst")
        self.assertContains(response, "Neo4j is unreachable")

    def test_old_version_is_read_only_and_offers_restore(self):
        self.backend()
        response = self.client.get(reverse("prompt_set_version", args=["stability", 1]))
        self.assertContains(response, "read-only")
        self.assertContains(response, "# old wording")
        self.assertContains(response, "v1+aaa")
        self.assertNotContains(response, "<textarea")
        self.assertNotContains(response, "?edit=1")
        self.assertContains(response, reverse("prompt_set_restore", args=["stability", 1]))
        self.assertContains(response, 'name="base_version" value="3"')

    def test_missing_version_shows_the_backend_error(self):
        self.backend()
        response = self.client.get(reverse("prompt_set_version", args=["stability", 9]))
        self.assertContains(response, "nope")
        self.assertNotContains(response, "read-only")

    def test_restore_posts_the_note_and_the_latest_number(self):
        self.backend(
            {
                ("POST", "/prompt-sets/stability/versions/1/restore"): (
                    200,
                    OLD_VERSION
                    | {"number": 4, "tag": "v4+aaa", "created": True, "previous_tag": "v3+ccc"},
                )
            }
        )
        response = self.client.post(
            reverse("prompt_set_restore", args=["stability", 1]),
            {"base_version": "3", "note": "back to the old wording"},
            follow=True,
        )
        self.assertIn(
            (
                "POST",
                "/prompt-sets/stability/versions/1/restore",
                {"base_version": 3, "note": "back to the old wording"},
            ),
            self.calls,
        )
        self.assertRedirects(response, reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "Restored version 1 as version 4")

    def test_restore_without_a_note_lets_the_backend_write_one(self):
        self.backend(
            {
                ("POST", "/prompt-sets/stability/versions/2/restore"): (
                    200,
                    PROMPT_VERSION | {"number": 4, "created": True, "previous_tag": "v3+ccc"},
                )
            }
        )
        self.client.post(
            reverse("prompt_set_restore", args=["stability", 2]), {"base_version": "3"}
        )
        self.assertIn(
            ("POST", "/prompt-sets/stability/versions/2/restore", {"base_version": 3}),
            self.calls,
        )

    def test_stale_restore_says_a_newer_version_exists(self):
        self.backend(
            {
                ("POST", "/prompt-sets/stability/versions/1/restore"): (
                    409,
                    {"detail": "version 4 is newer than 3"},
                )
            }
        )
        response = self.client.post(
            reverse("prompt_set_restore", args=["stability", 1]),
            {"base_version": "3"},
            follow=True,
        )
        self.assertContains(response, "A newer version exists")
        self.assertContains(response, "Not restored")

    def test_restore_with_neo4j_down(self):
        self.backend({("POST", "/prompt-sets/stability/versions/1/restore"): NEO4J_DOWN})
        response = self.client.post(
            reverse("prompt_set_restore", args=["stability", 1]),
            {"base_version": "3"},
            follow=True,
        )
        self.assertContains(response, "Neo4j is unreachable")

    def test_restore_needs_post(self):
        self.backend()
        response = self.client.get(reverse("prompt_set_restore", args=["stability", 1]))
        self.assertEqual(response.status_code, 405)

    def test_download_passes_the_yaml_through_with_its_file_name(self):
        body = "# old wording\nproperty: stability\n".encode()
        self.backend(
            {
                ("GET", "/prompt-sets/stability/download"): (
                    200,
                    yaml_response(body, "stability.yaml", "text/yaml; charset=utf-8"),
                )
            }
        )
        response = self.client.get(
            reverse("prompt_set_download", args=["stability"]) + "?version=1"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, body)
        self.assertEqual(response["Content-Type"], "text/yaml; charset=utf-8")
        self.assertEqual(response["Content-Disposition"], 'attachment; filename="stability.yaml"')
        method, path, kwargs = self.requests[-1]
        self.assertEqual((method, path), ("GET", "/prompt-sets/stability/download"))
        self.assertEqual(kwargs.get("params"), {"version": 1})

    def test_download_of_the_latest_sends_no_version(self):
        self.backend(
            {
                ("GET", "/prompt-sets/stability/download"): (
                    200,
                    yaml_response(b"x", "stability.yaml", "text/yaml"),
                )
            }
        )
        self.client.get(reverse("prompt_set_download", args=["stability"]))
        self.assertEqual(self.requests[-1][2].get("params"), {})

    def test_download_with_neo4j_down_says_so_on_the_page(self):
        self.backend({("GET", "/prompt-sets/stability/download"): NEO4J_DOWN})
        response = self.client.get(reverse("prompt_set_download", args=["stability"]), follow=True)
        self.assertRedirects(response, reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "Neo4j is unreachable")

    def test_zip_download_passes_through_with_its_file_name(self):
        self.backend(
            {
                ("GET", "/prompt-sets/download.zip"): (
                    200,
                    yaml_response(b"PK\x03\x04zip", "prompt-sets.zip", "application/zip"),
                )
            }
        )
        response = self.client.get(reverse("prompt_sets_zip"))
        self.assertEqual(response.content, b"PK\x03\x04zip")
        self.assertEqual(response["Content-Type"], "application/zip")
        self.assertEqual(response["Content-Disposition"], 'attachment; filename="prompt-sets.zip"')

    def test_upload_forwards_the_file_and_note(self):
        self.backend(
            {
                ("POST", "/prompt-sets/stability/upload"): (
                    200,
                    PROMPT_VERSION
                    | {"number": 4, "tag": "v4+eee", "created": True, "previous_tag": "v3+ccc"},
                )
            }
        )
        upload = SimpleUploadedFile("stability.yaml", b"property: stability\n", "text/yaml")
        response = self.client.post(
            reverse("prompt_set_upload", args=["stability"]),
            {"file": upload, "note": "from my laptop"},
            follow=True,
        )
        method, path, kwargs = next(r for r in self.requests if r[0] == "POST")
        self.assertEqual(path, "/prompt-sets/stability/upload")
        name, content, _ = kwargs["files"]["file"]
        self.assertEqual((name, content), ("stability.yaml", b"property: stability\n"))
        self.assertEqual(kwargs["data"], {"note": "from my laptop"})
        self.assertContains(response, "v3+ccc → v4+eee")

    def test_refused_upload_shows_why(self):
        self.backend(
            {
                ("POST", "/prompt-sets/stability/upload"): (
                    400,
                    {"detail": "property: expected stability"},
                )
            }
        )
        upload = SimpleUploadedFile("stability.yaml", b"property: colour\n", "text/yaml")
        response = self.client.post(
            reverse("prompt_set_upload", args=["stability"]), {"file": upload}, follow=True
        )
        self.assertContains(response, "property: expected stability")
        self.assertEqual(self.requests[0][2]["data"], {})

    def test_upload_without_a_file(self):
        self.backend()
        response = self.client.post(
            reverse("prompt_set_upload", args=["stability"]), {}, follow=True
        )
        self.assertContains(response, "No file")
        self.assertNotIn("POST", [method for method, _, _ in self.calls])

    def upload_zip(self, answer, **form):
        """The Prompts page after an upload that the backend answers with `answer`."""
        self.backend({("POST", "/prompt-sets/upload.zip"): answer})
        upload = SimpleUploadedFile("sets.zip", b"PK\x03\x04", "application/zip")
        return self.client.post(reverse("prompt_sets_upload"), {"file": upload, **form})

    def test_zip_upload_forwards_the_file_and_shows_what_was_added_and_skipped(self):
        response = self.upload_zip(
            (
                200,
                {
                    "results": [
                        {"property": "stability", "added": [17, 18], "skipped": 0, "latest": 18},
                        {"property": "overpotential", "added": [], "skipped": 25, "latest": 26},
                    ]
                },
            ),
            note="bulk",
        )
        method, path, kwargs = next(r for r in self.requests if r[0] == "POST")
        self.assertEqual(path, "/prompt-sets/upload.zip")
        self.assertEqual(kwargs["files"]["file"][:2], ("sets.zip", b"PK\x03\x04"))
        self.assertNotIn("data", kwargs)  # each version brings its own note
        self.assertContains(response, "<td>v17, v18</td><td>0</td><td>v18</td>", html=True)
        self.assertContains(response, "<td>none</td><td>25</td><td>v26</td>", html=True)
        # The list below shows the Prompt Sets as they are after the upload.
        self.assertContains(response, "v3+ccc")

    def test_an_uploaded_zip_without_versions_says_so(self):
        response = self.upload_zip((200, {"results": []}))
        self.assertContains(response, "The zip holds no versions")

    def test_an_invalid_zip_lists_every_problem_once(self):
        response = self.upload_zip(
            (
                400,
                {
                    "detail": "not a valid History Zip: colour.yaml: not listed; a.yaml: no text",
                    "errors": [
                        {"file": "colour.yaml", "error": "not listed"},
                        {"file": "a.yaml", "error": "no text"},
                    ],
                },
            )
        )
        self.assertContains(response, "Nothing was imported")
        self.assertContains(response, "<li><code>colour.yaml</code>: not listed</li>", html=True)
        self.assertContains(response, "<li><code>a.yaml</code>: no text</li>", html=True)
        self.assertContains(response, "no text", count=1)

    def test_a_conflicting_zip_lists_every_conflict(self):
        problems = ["stability: version 1 is stored with a different text", "stability: a gap"]
        response = self.upload_zip(
            (
                409,
                {"detail": "; ".join(problems), "errors": [{"error": text} for text in problems]},
            )
        )
        self.assertContains(response, "Nothing was imported")
        for problem in problems:
            self.assertContains(response, f"<li>{problem}</li>", html=True)

    def test_a_zip_refused_as_a_whole_says_why(self):
        for status, detail in ((400, "the file is not a zip"), (413, "the zip is over 20 MiB")):
            with self.subTest(status=status):
                response = self.upload_zip((status, {"detail": detail}))
                self.assertContains(response, "Nothing was imported")
                self.assertContains(response, detail)
                self.assertNotContains(response, "backend returned")

    def test_zip_upload_with_neo4j_down(self):
        response = self.upload_zip(NEO4J_DOWN)
        self.assertContains(response, "Neo4j is unreachable")
        # Neo4j may have gone away after the import: only a refusal promises that.
        self.assertNotContains(response, "Nothing was imported")

    def test_only_the_yaml_upload_takes_a_note(self):
        self.backend()
        self.assertNotContains(self.client.get(reverse("prompts")), 'name="note"')
        page = self.client.get(reverse("prompt_set", args=["stability"]))
        upload_form = page.content.decode().split(reverse("prompt_set_upload", args=["stability"]))[
            1
        ]
        self.assertIn('name="note"', upload_form.split("</form>")[0])

    TRIAL_RESULT: dict[str, Any] = {
        "doi": "10.1/a",
        "property": "stability",
        "method": "prompted",
        "rendition": "ocr",
        "model": "ministral",
        "prompt_version": "v1+aaa",
        "finding": {
            "doi": "10.1/a",
            "property": "stability",
            "reported": True,
            "values": [
                {
                    "quantity": "duration_h",
                    "value": 120.0,
                    "unit": "h",
                    "material": "CoP",
                    "conditions": None,
                    "evidence": {"quote": "stable for 120 h", "page": 4, "verified": True},
                }
            ],
            "statement": None,
        },
        "expected": {
            "doi": "10.1/a",
            "property": "stability",
            "known": True,
            "reported": True,
            "values": {"duration_h": [120.0]},
        },
        "used_as_example": False,
        "pages": [],
    }

    def test_trial_offers_every_version_and_defaults_to_the_latest(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, reverse("prompt_set_trial", args=["stability"]))
        self.assertContains(response, '<option value="">Latest (version 3)</option>', html=True)
        for number in (3, 2, 1):
            self.assertContains(response, f'<option value="{number}">', count=1)

    def test_trial_of_an_older_version_sends_its_number(self):
        self.backend({("POST", "/analysis/trial"): (200, self.TRIAL_RESULT)})
        response = self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": " 10.1/a ", "version": "1", "rendition": "ocr", "method": "prompted"},
        )
        self.assertIn(
            (
                "POST",
                "/analysis/trial",
                {
                    "doi": "10.1/a",
                    "property": "stability",
                    "rendition": "ocr",
                    "method": "prompted",
                    "version": 1,
                },
            ),
            self.calls,
        )
        self.assertContains(response, "v1+aaa")
        self.assertContains(response, "stable for 120 h")
        self.assertContains(response, "duration_h 120.0")
        self.assertContains(response, '<option value="1" selected>', count=1)

    def test_trial_of_the_latest_sends_no_version(self):
        self.backend({("POST", "/analysis/trial"): (200, self.TRIAL_RESULT)})
        self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": "10.1/a", "version": "", "rendition": "pypdf", "method": "retrieval"},
        )
        sent = next(body for method, _, body in self.calls if method == "POST")
        self.assertNotIn("version", sent)
        self.assertEqual((sent["rendition"], sent["method"]), ("pypdf", "retrieval"))

    def test_trial_says_when_the_property_was_not_assessed_for_the_document(self):
        expected = {**self.TRIAL_RESULT["expected"], "known": False, "reported": None, "values": {}}
        result = {**self.TRIAL_RESULT, "expected": expected}
        self.backend({("POST", "/analysis/trial"): (200, result)})
        response = self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": "10.1/a", "version": "", "rendition": "ocr", "method": "prompted"},
        )
        self.assertContains(response, "not assessed for this Document")

    def trial_page(self, result):
        self.backend({("POST", "/analysis/trial"): (200, result)})
        return self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": "10.1/a", "version": "", "rendition": "ocr", "method": "prompted"},
        )

    def test_the_heading_of_a_trial_result_links_to_its_trace(self):
        url = "https://langfuse.example/project/p1/traces/t-trial"
        response = self.trial_page({**self.TRIAL_RESULT, "langfuse_trace_url": url})
        heading = response.content.decode().split('<h3 class="section-title">Result')[1]
        self.assertIn(
            f'<a href="{url}" target="_blank" rel="noopener">Trace ↗</a>',
            heading.split("</h3>")[0],
        )

    def test_a_trial_result_without_a_link_shows_none(self):
        # None when untraced or not configured; absent from an older backend.
        for result in ({**self.TRIAL_RESULT, "langfuse_trace_url": None}, self.TRIAL_RESULT):
            response = self.trial_page(result)
            self.assertContains(response, "stable for 120 h")
            self.assertNotContains(response, "Trace ↗")

    def test_failed_trial_shows_why(self):
        self.backend({("POST", "/analysis/trial"): NEO4J_DOWN})
        response = self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": "10.1/a", "version": "", "rendition": "ocr", "method": "prompted"},
        )
        self.assertContains(response, "Neo4j is unreachable")
        self.assertContains(response, 'value="10.1/a"')

    def test_unknown_property_is_404(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["colour"]))
        self.assertEqual(response.status_code, 404)


CORPUS_RUN = {
    **RUN,
    "id": "c1",
    "scope": "corpus",
    "dois": ["10.1/a", "10.1/b"],
    "not_covered": ["10.1/c"],
}


class AnalysisExportTest(SimpleTestCase):
    def backend(self):
        routes = {("POST", "/corpus/export"): (200, "doi,in_ground_truth\n")}
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def test_exports_are_proxied(self):
        self.backend()
        response = self.client.get(reverse("analysis_export") + "?format=matrix&run_ids=c1")
        self.assertEqual(response["Content-Type"], "text/csv; charset=utf-8")
        self.assertIn("reporting_matrix.csv", response["Content-Disposition"])
        self.assertEqual(
            self.calls[-1], ("POST", "/corpus/export?format=matrix.csv", {"run_ids": ["c1"]})
        )
        response = self.client.get(reverse("analysis_export") + "?format=findings&run_ids=r1")
        self.assertIn("findings.csv", response["Content-Disposition"])
        self.assertEqual(
            self.calls[-1], ("POST", "/corpus/export?format=findings.csv", {"run_ids": ["r1"]})
        )

    def test_export_without_selection_exports_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("analysis_export"), {"format": "matrix", "run_ids": [""]}
        )
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        self.assertEqual(self.calls, [])
        with patch.object(analysis_views.httpx, "Client", FakeBackend({}, [])):
            page = self.client.get(reverse("analysis"))
        self.assertContains(page, "No Analysis Runs selected.")

    def test_benchmark_csv_without_runs_downloads_nothing(self):
        self.backend()
        response = self.client.get(reverse("benchmark_csv") + "?runs=")
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        self.assertEqual(self.calls, [])

    def test_exports_can_be_posted_from_the_runs_form(self):
        self.backend()
        response = self.client.post(
            reverse("analysis_export"), {"format": "matrix", "run_ids": ["c1"]}
        )
        self.assertIn("reporting_matrix.csv", response["Content-Disposition"])
        self.assertEqual(
            self.calls[-1], ("POST", "/corpus/export?format=matrix.csv", {"run_ids": ["c1"]})
        )


class DocumentPickerTest(SimpleTestCase):
    """The Selected Documents picker on the Analysis page."""

    def page(self, documents, runs=()):
        routes = {
            ("GET", "/documents"): (200, {"documents": documents, "count": len(documents)}),
            ("GET", "/analysis/runs"): (200, {"runs": list(runs), "count": len(runs)}),
        }
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, []))
        target.start()
        self.addCleanup(target.stop)
        return self.client.get(reverse("analysis"))

    def test_one_checkbox_row_per_document_with_a_ground_truth_marker(self):
        outside = {**corpus_document(DOI_B), "in_ground_truth": False}
        response = self.page([corpus_document(DOI_A), outside])
        self.assertContains(
            response, f'<input type="checkbox" name="dois" value="{DOI_A}"', html=False
        )
        self.assertContains(
            response, f'<input type="checkbox" name="dois" value="{DOI_B}"', html=False
        )
        self.assertContains(response, f'data-doi="{DOI_A}" data-ground-truth="1"', html=False)
        self.assertContains(response, f'data-doi="{DOI_B}" data-ground-truth="0"', html=False)
        self.assertContains(
            response, '<input type="radio" name="scope" value="custom">', html=False
        )

    def test_only_documents_in_a_completed_run_count_as_analysed(self):
        doi_c = "10.1/c"
        runs = [
            {**RUN, "id": "done", "state": "completed", "dois": [DOI_A]},
            {**RUN, "id": "busy", "state": "running", "dois": [DOI_B]},
            {**RUN, "id": "broken", "state": "failed", "dois": [doi_c]},
        ]
        documents = [corpus_document(DOI_A), corpus_document(DOI_B), corpus_document(doi_c)]
        response = self.page(documents, runs)
        for doi, analysed in [(DOI_A, "1"), (DOI_B, "0"), (doi_c, "0")]:
            self.assertContains(
                response,
                f'data-doi="{doi}" data-ground-truth="1" data-analysed="{analysed}"',
                html=False,
            )

    def test_not_yet_analysed_is_offered_only_when_the_runs_are_known(self):
        response = self.page([corpus_document(DOI_A)])
        self.assertContains(response, '<button class="btn" type="button" data-pick="not_analysed">')
        routes = {
            ("GET", "/documents"): (200, {"documents": [corpus_document(DOI_A)], "count": 1}),
            ("GET", "/analysis/runs"): (502, {"detail": "Neo4j down"}),
        }
        with patch.object(analysis_views.httpx, "Client", FakeBackend(routes, [])):
            response = self.client.get(reverse("analysis"))
        self.assertContains(
            response,
            'data-pick="not_analysed" disabled title="The Analysis Runs could not be read"',
        )

    def test_rows_show_readiness_per_rendition(self):
        document = corpus_document(DOI_A, pypdf=("exists", "indexed"), ocr=("exists", "stale"))
        response = self.page([document, corpus_document(DOI_B, ocr=("failed", "not_indexed"))])
        self.assertContains(
            response,
            '<td data-rendition="pypdf"><span class="status-badge status-ok">extracted</span>'
            '<span class="status-badge status-ok">indexed</span></td>',
            html=True,
        )
        self.assertContains(
            response,
            '<td data-rendition="ocr"><span class="status-badge status-ok">extracted</span>'
            '<span class="status-badge status-warn">stale</span></td>',
            html=True,
        )
        self.assertContains(
            response,
            '<td data-rendition="ocr"><span class="status-badge status-fail">extraction failed</span>'
            '<span class="status-badge status-warn">not indexed</span></td>',
            html=True,
        )


def scoped_run(run_id, scope, started_at="2026-12-08T10:00:00+00:00", **fields):
    return {
        **RUN,
        "id": run_id,
        "scope": scope,
        "started_at": started_at,
        "dois": ["10.1/a"],
        **fields,
    }


PARAMETER_HEADERS = (
    "Temperature",
    "Max tokens",
    "Top P",
    "Reasoning effort",
    "Seed",
    "Presence penalty",
    "Top K",
    "JSON schema",
)


class RunsTableTest(SimpleTestCase):
    """The one runs table of the Analysis page, for every Run Scope."""

    def page(self, runs, query="", documents=None):
        routes = {("GET", "/analysis/runs"): (200, {"runs": list(runs), "count": len(runs)})}
        if documents is not None:
            routes[("GET", "/documents")] = documents
        self.calls = []
        with patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls)):
            return self.client.get(reverse("analysis") + query)

    def run_links(self, response):
        """The run ids the runs table lists, in order."""
        html = response.content.decode()
        return [
            run_id
            for run_id in ("g1", "c1", "x1", "g2")
            if f'name="run_ids" value="{run_id}"' in html
        ]

    def test_analysis_page_shows_run_scope(self):
        response = self.page([CORPUS_RUN])
        self.assertContains(response, "<td>corpus</td>", html=False)

    def test_the_runs_table_shows_the_model_parameters(self):
        recorded = scoped_run(
            "g1",
            "ground_truth",
            temperature=0.0,
            max_tokens=2048,
            top_p=0.9,
            reasoning_effort="high",
            seed=0,
            presence_penalty=1.5,
            top_k=20,
            use_json_schema=True,
        )
        # Stored before seed, presence_penalty, top_k and use_json_schema existed.
        not_sent = scoped_run(
            "c1", "corpus", temperature=None, max_tokens=2048, top_p=None, reasoning_effort=None
        )
        old = scoped_run("g2", "ground_truth")  # stored before the values were recorded
        response = self.page([recorded, not_sent, old], query="?scope=all")
        for header in PARAMETER_HEADERS:
            self.assertContains(response, f"<th>{header}</th>", html=False)
        html = response.content.decode()
        g1 = html[html.index('data-run="g1"') : html.index('data-run="c1"')]
        c1 = html[html.index('data-run="c1"') : html.index('data-run="g2"')]
        g2 = html[html.index('data-run="g2"') :]
        self.assertIn(
            '<td class="temperature">0.0</td><td class="max-tokens">2048</td>'
            '<td class="top-p">0.9</td><td class="reasoning-effort">high</td>'
            '<td class="seed">0</td><td class="presence-penalty">1.5</td>'
            '<td class="top-k">20</td><td class="json-schema">on</td>',
            g1,
        )
        # "Not sent" is a dash, "not recorded" a question mark.
        self.assertIn(
            '<td class="temperature">–</td><td class="max-tokens">2048</td>'
            '<td class="top-p">–</td><td class="reasoning-effort">–</td>'
            '<td class="seed">–</td><td class="presence-penalty">–</td>'
            '<td class="top-k">–</td><td class="json-schema">?</td>',
            c1,
        )
        self.assertIn(
            '<td class="temperature">?</td><td class="max-tokens">?</td>'
            '<td class="top-p">?</td><td class="reasoning-effort">?</td>'
            '<td class="seed">?</td><td class="presence-penalty">?</td>'
            '<td class="top-k">?</td><td class="json-schema">?</td>',
            g2,
        )

    def test_the_runs_table_shows_the_prompt_set_version_of_each_property(self):
        numbered = scoped_run(
            "g1",
            "ground_truth",
            prompt_versions={"stability": "v2+abc", "overpotential": "v3+def"},
            prompt_numbers={"stability": 2, "overpotential": 3},
        )
        # Stored before the numbers were recorded: the tag is all there is.
        tagged = scoped_run(
            "c1", "corpus", prompt_versions={"overpotential": "2+abc"}, prompt_numbers={}
        )
        unrecorded = scoped_run("g2", "ground_truth", prompt_versions={})
        for run, shown in (
            (numbered, "Overpotential v3, Stability v2"),
            (tagged, "Overpotential 2+abc"),
            (unrecorded, "not recorded"),
        ):
            with self.subTest(run["id"]):
                html = self.page([run]).content.decode()
                self.assertIn("<th>Prompt Set Versions</th>", html)
                cell = found(r'<td class="prompt-set-versions wrap"[^>]*>(.*?)</td>', html)
                self.assertEqual(cell[1], shown)

    def test_the_column_menus_name_headers_of_their_tables(self):
        """The Columns menus find columns by header text, so a renamed header must be renamed
        there too, or it would silently stay shown (or could be hidden)."""
        run = scoped_run("g1", "ground_truth")
        routes = {
            ("GET", "/analysis/runs"): (200, {"runs": [run], "count": 1}),
            ("POST", "/benchmark"): (200, REPORT),
        }
        with patch.object(analysis_views.httpx, "Client", FakeBackend(routes, [])):
            html = self.client.post(
                reverse("analysis"), {"action": "benchmark", "run_ids": ["g1"]}
            ).content.decode()
        tables = {
            name: (attributes, re.findall(r"<th[^>]*>(?:<span[^>]*>)?([^<]+)", head))
            for attributes, name, head in re.findall(
                r'<table([^>]*data-columns="(\w+)"[^>]*)>(.*?)</thead>', html, re.DOTALL
            )
        }
        self.assertEqual(set(tables), {"runs", "benchmark"})
        expected = {
            "runs": (
                {"Select", "Run", "Method / Rendition"},
                {*PARAMETER_HEADERS, "Chunk version", "Not covered"} - {"Seed"},
            ),
            "benchmark": ({"Method / Rendition", "Property"}, set(PARAMETER_HEADERS)),
        }
        for name, (attributes, headers) in tables.items():
            with self.subTest(table=name):
                fixed, hidden = (
                    set(found(rf'data-columns-{kind}="([^"]*)"', attributes)[1].split(","))
                    for kind in ("fixed", "hidden")
                )
                self.assertEqual((fixed, hidden), expected[name])
                self.assertLessEqual(fixed | hidden, set(headers))
                self.assertIn(f'data-columns-menu="{name}"', html)

    def test_latest_is_per_group_as_the_backend_gives_it(self):
        # Which runs are repeats of each other is the backend's to say, whatever else they show.
        runs = [
            scoped_run("b", "ground_truth", "2026-12-10T10:00:00+00:00", group="other"),
            scoped_run("a-new", "ground_truth", "2026-12-09T10:00:00+00:00", temperature=0.7),
            scoped_run("a-old", "ground_truth", "2026-12-08T10:00:00+00:00", temperature=0.0),
        ]
        rows = self.page(runs, "?select=latest").context["runs_shown"]
        self.assertEqual([row["latest"] for row in rows], [True, True, False])
        self.assertEqual([row["ticked"] for row in rows], [True, True, False])

    def test_the_scope_filter_shows_the_runs_of_one_scope(self):
        runs = [
            scoped_run("g1", "ground_truth"),
            scoped_run("c1", "corpus"),
            scoped_run("x1", "custom"),
        ]
        self.assertEqual(self.run_links(self.page(runs)), ["g1", "c1", "x1"])
        self.assertEqual(self.run_links(self.page(runs, "?scope=corpus")), ["c1"])
        self.assertEqual(self.run_links(self.page(runs, "?scope=custom")), ["x1"])
        self.assertEqual(self.run_links(self.page(runs, "?scope=nonsense")), ["g1", "c1", "x1"])

    def latest_runs(self):
        """Newest first, as GET /analysis/runs lists them; all prompted/ocr/ministral but g3."""
        return [
            scoped_run("f1", "corpus", "2026-12-10T10:00:00+00:00", state="failed"),
            scoped_run("g2", "ground_truth", "2026-12-09T10:00:00+00:00"),
            scoped_run("c1", "corpus", "2026-12-08T12:00:00+00:00"),
            scoped_run("g1", "ground_truth", "2026-12-08T10:00:00+00:00"),
            scoped_run(
                "g3", "ground_truth", "2026-12-07T10:00:00+00:00", model="other", group="g3"
            ),
        ]

    def marked_latest(self, response):
        html = response.content.decode()
        return [
            run_id
            for run_id in ("f1", "g2", "c1", "g1", "g3")
            if f'data-run="{run_id}" data-latest="1"' in html
        ]

    def test_latest_marks_the_newest_completed_run_per_method_rendition_and_model(self):
        response = self.page(self.latest_runs())
        self.assertEqual(self.marked_latest(response), ["g2", "g3"])
        self.assertContains(response, '<span class="pill">Latest</span>', count=2, html=True)

    def test_latest_follows_the_scope_filter(self):
        response = self.page(self.latest_runs(), "?scope=corpus")
        self.assertEqual(self.marked_latest(response), ["c1"])

    def test_select_latest_ticks_the_latest_runs_of_the_filter(self):
        response = self.page(self.latest_runs(), "?scope=ground_truth&select=latest")
        html = response.content.decode()
        ticked = [
            run_id
            for run_id in ("g2", "g1", "g3")
            if f'name="run_ids" value="{run_id}" checked' in html
        ]
        self.assertEqual(ticked, ["g2", "g3"])
        self.assertContains(
            response,
            '<a class="btn btn-link" id="select-latest" '
            'href="?scope=ground_truth&amp;select=latest">'
            "Select latest</a>",
            html=True,
        )

    def test_without_select_latest_nothing_is_ticked(self):
        html = self.page(self.latest_runs()).content.decode()
        self.assertNotIn('name="run_ids" value="g2" checked', html)

    def test_documents_and_not_covered_columns(self):
        runs = [
            scoped_run("c1", "corpus", dois=["10.1/a", "10.1/b"]),
            scoped_run("g1", "ground_truth", dois=["10.1/a", "10.1/b", "10.1/e"]),
        ]
        dois = ("10.1/d", "10.1/a", "10.1/b", "10.1/c")
        documents = (200, {"documents": [corpus_document(doi) for doi in dois]})
        response = self.page(runs, documents=documents)
        self.assertContains(response, '<td class="documents">2</td>', html=True)
        self.assertContains(response, '<td class="documents">3</td>', html=True)
        self.assertContains(
            response, '<td class="not-covered" title="10.1/c, 10.1/d">2</td>', html=True
        )
        self.assertContains(response, '<td class="not-covered">-</td>', count=1, html=True)

    def test_the_documents_are_listed_only_once(self):
        # GET /corpus lists every Document again, which takes seconds.
        self.page([scoped_run("c1", "corpus")], documents=(200, {"documents": []}))
        paths = [path for _, path, _ in self.calls]
        self.assertEqual(paths.count("/documents"), 1)
        self.assertNotIn("/corpus", paths)

    def test_not_covered_is_unknown_when_the_documents_cannot_be_listed(self):
        response = self.page([scoped_run("c1", "corpus")], documents=(502, {"detail": "disk gone"}))
        self.assertContains(
            response,
            '<td class="not-covered" '
            'title="GET /documents: backend returned 502: disk gone">?</td>',
            html=True,
        )

    def test_every_action_acts_on_the_ticked_runs(self):
        response = self.page([scoped_run("g1", "ground_truth")])
        export = reverse("analysis_export")
        for button in [
            '<button class="btn" type="submit" name="action" value="benchmark" data-needs-runs>'
            "Benchmark</button>",
            f'<button class="btn" type="submit" formaction="{export}" name="format" '
            'value="findings" data-needs-runs>Findings CSV</button>',
            f'<button class="btn" type="submit" formaction="{export}" name="format" '
            'value="matrix" data-needs-runs>Reporting Matrix CSV</button>',
        ]:
            self.assertContains(response, button, html=True)
        self.assertContains(response, 'value="delete_runs" data-needs-runs', html=False)
        self.assertNotContains(response, "None selected")

    def test_the_langfuse_column_links_each_traced_run_to_its_session(self):
        session = "https://langfuse.example/project/p1/sessions/g1"
        runs = [
            scoped_run("g1", "ground_truth", langfuse_session_url=session),
            scoped_run("c1", "corpus", langfuse_session_url=None),
            scoped_run("g2", "ground_truth"),  # an older payload without the field
        ]
        response = self.page(runs)
        self.assertContains(response, "<th>Langfuse</th>", html=False)
        html = response.content.decode()
        g1 = html[html.index('data-run="g1"') : html.index('data-run="c1"')]
        c1 = html[html.index('data-run="c1"') : html.index('data-run="g2"')]
        g2 = html[html.index('data-run="g2"') : html.index("</tbody>")]
        self.assertIn(
            f'<td class="langfuse"><a href="{session}" target="_blank" rel="noopener">'
            "Session ↗</a></td>",
            g1,
        )
        self.assertIn('<td class="langfuse"></td>', c1)
        self.assertIn('<td class="langfuse"></td>', g2)
        # The column sits beside the checkboxes; ticking and "Select latest" still work.
        self.assertEqual(self.run_links(response), ["g1", "c1", "g2"])

    def test_without_a_linked_run_there_is_no_langfuse_column(self):
        runs = [
            scoped_run("g1", "ground_truth", langfuse_session_url=None),
            scoped_run("c1", "corpus"),
        ]
        response = self.page(runs)
        self.assertNotContains(response, "<th>Langfuse</th>", html=False)
        self.assertNotContains(response, 'class="langfuse"', html=False)

    def test_the_scope_filter_links_mark_the_current_scope(self):
        response = self.page([scoped_run("g1", "ground_truth")], "?scope=ground_truth")
        self.assertContains(
            response,
            '<a class="btn btn-link" href="?scope=ground_truth" aria-current="page">'
            "Ground Truth</a>",
            html=True,
        )
        self.assertContains(
            response, '<a class="btn btn-link" href="?scope=all">All</a>', html=True
        )


CHAT_PARAMETERS = {
    "temperature": 0.0,
    "max_tokens": 2048,
    "use_json_schema": True,
    "top_p": None,
    "reasoning_effort": None,
    "seed": None,
    "presence_penalty": None,
    "top_k": None,
    "request_timeout": 600.0,
}
OCR_PARAMETERS = {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0}
REGISTRY = {
    "default_model": "local-chat",
    "default_embedding_model": "local-embed",
    "providers": {
        "local": {"base_url": "http://local:8080", "profile": "llamacpp"},
        "cloud": {"base_url": "https://cloud/v1", "api_key": "${CLOUD_KEY}", "requires_key": True},
    },
    "models": {
        "local-chat": {"provider": "local", "role": "chat", "parameters": CHAT_PARAMETERS},
        "local-embed": {"provider": "local", "role": "embedding"},
        "cloud-chat": {"provider": "cloud", "role": "chat", "parameters": CHAT_PARAMETERS},
        "local-ocr": {"provider": "local", "role": "ocr", "parameters": OCR_PARAMETERS},
    },
}
REGISTRY_PAYLOAD = {
    "revision": "rev1",
    "registry": REGISTRY,
    "keys": {
        "local": {"source": "none", "env_var": None, "masked": None},
        "cloud": {"source": "none", "env_var": "CLOUD_KEY", "masked": None},
    },
}
LLM_STATUS = {
    "chat_model": "local-chat",
    "embedding_model": "local-embed",
    "ocr_model": None,
    "providers": {
        "local": {
            "state": "available",
            "detail": "",
            "base_url": "http://local:8080/v1",
            "profile": "llamacpp",
            "models": ["local-chat", "local-embed"],
            "listed_models": ["local-chat", "fresh-model"],
        },
        "cloud": {
            "state": "not configured",
            "detail": "needs an API key: enter it on the Models page or set CLOUD_KEY",
            "base_url": "https://cloud/v1",
            "models": ["cloud-chat"],
            "listed_models": [],
        },
    },
    "models": {
        "local-chat": {"provider": "local", "role": "chat", "state": "available", "listed": True},
        "local-embed": {
            "provider": "local",
            "role": "embedding",
            "state": "available",
            "listed": False,
        },
        "cloud-chat": {
            "provider": "cloud",
            "role": "chat",
            "state": "not configured",
            "listed": None,
        },
    },
}


class ModelsPageTest(SimpleTestCase):
    def backend(self, overrides=None):
        routes = {
            ("GET", "/llm/registry"): (200, json.loads(json.dumps(REGISTRY_PAYLOAD))),
            ("GET", "/llm/status"): (200, LLM_STATUS),
            ("PUT", "/llm/registry"): (200, REGISTRY_PAYLOAD),
            ("PUT", "/llm/providers/cloud/secret"): (200, REGISTRY_PAYLOAD),
            ("DELETE", "/llm/providers/cloud/secret"): (200, REGISTRY_PAYLOAD),
        }
        routes.update(overrides or {})
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def saved_registry(self):
        puts = [
            body for method, path, body in self.calls if (method, path) == ("PUT", "/llm/registry")
        ]
        self.assertEqual(len(puts), 1)
        self.assertEqual(puts[0]["base_revision"], "rev1")
        return puts[0]["registry"]

    def post(self, **data):
        return self.client.post(reverse("models"), {"base_revision": "rev1", **data}, follow=True)

    def test_page_shows_honest_statuses_and_suggestions(self):
        self.backend()
        response = self.client.get(reverse("models"))
        self.assertContains(response, "not configured")
        self.assertContains(response, "set CLOUD_KEY")
        self.assertContains(response, 'value="fresh-model"')  # listed, not registered
        self.assertNotContains(response, 'name="listed" value="local-chat"')
        self.assertContains(response, "profile: llamacpp")
        self.assertContains(response, reverse("models"))

    def test_save_defaults_sends_the_whole_registry_with_the_revision(self):
        self.backend()
        self.post(
            action="save_defaults",
            default_model="cloud-chat",
            default_embedding_model="local-embed",
        )
        saved = self.saved_registry()
        self.assertEqual(saved["default_model"], "cloud-chat")
        self.assertNotIn("default_ocr_model", saved)

    def test_a_warning_about_a_router_is_shown_beside_the_success(self):
        warning = "The router 'local' did not confirm its settings"
        self.backend({("PUT", "/llm/registry"): (200, {**REGISTRY_PAYLOAD, "warnings": [warning]})})
        response = self.post(action="delete_model", model="cloud-chat")
        self.assertContains(response, '<p class="success">Removed the model cloud-chat.</p>')
        self.assertContains(
            response, f'<p class="warning">{warning.replace("'", "&#x27;")}</p>', html=False
        )

    def test_a_save_waits_while_the_routers_reload(self):
        # The backend waits up to 65 s for the routers, and as long again to undo a refused save.
        self.backend()
        timeouts = []
        fake = analysis_views.httpx.Client

        def client(timeout=None):
            timeouts.append(timeout)
            return fake

        with patch.object(analysis_views.httpx, "Client", client):
            self.post(action="delete_model", model="cloud-chat")
        sent = [method for method, _, _ in self.calls]
        self.assertGreater(timeouts[sent.index("PUT")], 2 * 65)

    def test_add_provider_never_puts_the_key_in_the_registry(self):
        self.backend({("PUT", "/llm/providers/mistral/secret"): (200, REGISTRY_PAYLOAD)})
        response = self.post(
            action="add_provider",
            name="Mistral",
            base_url="https://api.mistral.ai/v1",
            api_key="sk-secret-1234",
            requires_key="on",
        )
        saved = self.saved_registry()
        self.assertEqual(
            saved["providers"]["mistral"],
            {"base_url": "https://api.mistral.ai/v1", "requires_key": True},
        )
        self.assertNotIn("sk-secret-1234", json.dumps(saved))
        self.assertIn(
            ("PUT", "/llm/providers/mistral/secret", {"api_key": "sk-secret-1234"}), self.calls
        )
        self.assertContains(response, "Added the Provider mistral.")

    def test_a_key_in_the_env_var_field_is_refused_before_sending(self):
        self.backend()
        response = self.post(
            action="add_provider", name="x", base_url="http://x", env_var="sk-123 456"
        )
        self.assertContains(response, "must be a name like OPENAI_API_KEY")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def router_backend(self):
        """`local` as a llama.cpp router, with server settings on its chat model."""
        payload = json.loads(json.dumps(REGISTRY_PAYLOAD))
        payload["registry"]["providers"]["local"]["router"] = True
        payload["registry"]["models"]["local-chat"]["server"] = {"ctx-size": "8192"}
        self.backend({("GET", "/llm/registry"): (200, payload)})

    def test_saving_a_provider_keeps_that_it_is_a_router(self):
        self.router_backend()
        self.post(action="update_provider", name="local", base_url="http://moved:8080")
        self.assertEqual(
            self.saved_registry()["providers"]["local"],
            {"base_url": "http://moved:8080", "router": True},
        )

    def test_saving_a_model_keeps_its_server_settings(self):
        self.router_backend()
        self.post(action="save_model", model="local-chat", role="embedding")
        self.assertEqual(
            self.saved_registry()["models"]["local-chat"],
            {"provider": "local", "role": "embedding", "server": {"ctx-size": "8192"}},
        )

    def test_adding_a_registered_model_again_keeps_its_server_settings(self):
        self.router_backend()
        self.post(action="add_models", provider="local", manual="local-chat, new", role="embedding")
        models = self.saved_registry()["models"]
        self.assertEqual(
            models["local-chat"],
            {"provider": "local", "role": "embedding", "server": {"ctx-size": "8192"}},
        )
        self.assertEqual(models["new"], {"provider": "local", "role": "embedding"})

    def test_delete_provider_removes_its_models(self):
        self.backend()
        self.post(action="delete_provider", name="cloud")
        saved = self.saved_registry()
        self.assertNotIn("cloud", saved["providers"])
        self.assertNotIn("cloud-chat", saved["models"])

    def test_add_listed_and_typed_models_with_a_role(self):
        self.backend()
        self.post(
            action="add_models",
            provider="local",
            listed=["fresh-model"],
            manual="typed-one, typed-two",
            role="chat",
            temperature="0",
            max_tokens="2048",
            use_json_schema="on",
            top_p_not_sent="on",
            reasoning_effort="",
            seed_not_sent="on",
            presence_penalty_not_sent="on",
            top_k_not_sent="on",
            request_timeout="600",
        )
        models = self.saved_registry()["models"]
        for name in ("fresh-model", "typed-one", "typed-two"):
            self.assertEqual(
                models[name], {"provider": "local", "role": "chat", "parameters": CHAT_PARAMETERS}
            )

    def test_each_model_shows_the_parameters_of_its_role(self):
        self.backend()
        response = self.client.get(reverse("models"))
        self.assertContains(response, 'name="max_tokens" value="2048"')
        self.assertContains(response, 'name="max_tokens" value="16384"')
        self.assertContains(response, 'name="request_timeout" value="600.0"')
        self.assertContains(response, 'name="use_json_schema" checked')
        # local-embed's form sends no parameters: its fields are hidden and disabled
        embed_form = (
            response.content.decode()
            .split('name="model" value="local-embed"')[1]
            .split("</form>")[0]
        )
        self.assertRegex(
            embed_form, r'<input[^>]*name="temperature"[^>]*min="0" max="2" step="any" disabled>'
        )
        self.assertNotIn('name="temperature" value', embed_form)

    def test_edit_a_chat_models_parameters(self):
        self.backend()
        response = self.post(
            action="save_model",
            model="cloud-chat",
            role="chat",
            temperature="0.7",
            max_tokens="8192",
            request_timeout="99",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"],
            {
                "provider": "cloud",
                "role": "chat",
                "parameters": {
                    "temperature": 0.7,
                    "max_tokens": 8192,
                    "use_json_schema": False,
                    "request_timeout": 99.0,
                },
            },
        )
        self.assertContains(response, "Saved cloud-chat")

    def test_a_chat_model_saves_top_p_and_reasoning_effort(self):
        self.backend()
        self.post(
            action="save_model",
            model="cloud-chat",
            role="chat",
            temperature="0.7",
            max_tokens="8192",
            top_p="0.9",
            reasoning_effort="high",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {
                "temperature": 0.7,
                "max_tokens": 8192,
                "use_json_schema": False,
                "top_p": 0.9,
                "reasoning_effort": "high",
            },
        )

    def test_not_sent_saves_null(self):
        self.backend()
        self.post(
            action="save_model",
            model="cloud-chat",
            role="chat",
            temperature="",
            temperature_not_sent="on",
            max_tokens="8192",
            max_tokens_not_sent="on",
            top_p="",
            top_p_not_sent="on",
            reasoning_effort="",
            use_json_schema="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {
                "temperature": None,
                "max_tokens": 8192,
                "use_json_schema": True,
                "top_p": None,
                "reasoning_effort": None,
            },
        )

    def save_chat_model(self, **fields):
        """The response to saving cloud-chat with a complete form changed by `fields`."""
        form = {
            "temperature": "0",
            "max_tokens": "10",
            "top_p_not_sent": "on",
            "reasoning_effort": "",
            "seed_not_sent": "on",
            "presence_penalty_not_sent": "on",
            "top_k_not_sent": "on",
            "request_timeout": "600",
        } | fields
        form = {key: value for key, value in form.items() if value is not None}
        return self.post(action="save_model", model="cloud-chat", role="chat", **form)

    def test_a_chat_model_saves_seed_presence_penalty_top_k_and_request_timeout(self):
        self.backend()
        self.save_chat_model(
            seed="9007199254740993",  # more digits than a float holds
            seed_not_sent=None,
            presence_penalty="-1.5",
            presence_penalty_not_sent=None,
            top_k="20",
            top_k_not_sent=None,
            request_timeout="90.5",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {
                "temperature": 0.0,
                "max_tokens": 10,
                "use_json_schema": False,
                "top_p": None,
                "reasoning_effort": None,
                "seed": 9007199254740993,
                "presence_penalty": -1.5,
                "top_k": 20,
                "request_timeout": 90.5,
            },
        )

    def test_a_zero_seed_and_presence_penalty_survive_a_save_and_reload(self):
        self.backend()
        self.save_chat_model(
            seed="0",
            seed_not_sent=None,
            presence_penalty="0",
            presence_penalty_not_sent=None,
        )
        saved = self.saved_registry()["models"]["cloud-chat"]
        self.assertEqual(
            (saved["parameters"]["seed"], saved["parameters"]["presence_penalty"]), (0, 0)
        )
        form = self.model_form(self.page_with(**{"cloud-chat": saved}), "cloud-chat")
        self.assertRegex(form, r'name="seed" value="0"')
        self.assertRegex(form, r'name="presence_penalty" value="0.0"')
        self.assertNotRegex(form, r'name="seed_not_sent" checked')
        self.assertNotRegex(form, r'name="presence_penalty_not_sent" checked')
        self.assertRegex(form, r'name="top_k_not_sent" checked')

    def test_request_timeout_is_shown_for_every_role_but_embedding(self):
        page = self.page_with(bare={"provider": "local"})
        for name in ("local-chat", "bare", "local-ocr"):
            self.assertRegex(
                self.model_form(page, name),
                r'<input[^>]*name="request_timeout"[^>]*min="0" step="any">',
                name,
            )
        self.assertRegex(
            self.model_form(page, "local-embed"),
            r'<input[^>]*name="request_timeout"[^>]*step="any" disabled>',
        )
        self.assertNotIn("request_timeout_not_sent", page)

    def page_with(self, **models):
        """The Models page with some of the registry's models replaced."""
        payload = json.loads(json.dumps(REGISTRY_PAYLOAD))
        payload["registry"]["models"].update(models)
        self.backend({("GET", "/llm/registry"): (200, payload)})
        return self.client.get(reverse("models")).content.decode()

    @staticmethod
    def model_form(page, name):
        return page.split(f'name="model" value="{name}"')[1].split("</form>")[0]

    def test_a_chat_models_form_shows_its_values_and_not_sent_choices(self):
        page = self.page_with(
            **{
                "cloud-chat": {
                    "provider": "cloud",
                    "role": "chat",
                    "parameters": {
                        **CHAT_PARAMETERS,
                        "temperature": None,
                        "top_p": 0.9,
                        "reasoning_effort": "high",
                    },
                }
            }
        )
        form = self.model_form(page, "cloud-chat")
        self.assertRegex(form, r'name="temperature_not_sent" checked')
        self.assertNotRegex(form, r'name="temperature" value')
        self.assertRegex(form, r'name="top_p" value="0.9" min="0" max="1" step="any"')
        self.assertNotRegex(form, r'name="top_p_not_sent" checked')
        self.assertRegex(form, r'<option value="high" selected>high</option>')
        self.assertRegex(form, r'<option value="">not sent</option>')
        for effort in ("none", "minimal", "low", "medium", "xhigh", "max"):
            self.assertIn(f'<option value="{effort}">{effort}</option>', form)
        # max_tokens and use_json_schema have no "not sent"
        self.assertNotIn("max_tokens_not_sent", form)
        self.assertNotIn("use_json_schema_not_sent", form)

    def test_a_chat_model_with_null_values_shows_them_as_not_sent(self):
        form = self.model_form(self.page_with(), "local-chat")
        self.assertRegex(form, r'name="top_p_not_sent" checked')
        self.assertRegex(form, r'<option value="" selected>not sent</option>')
        self.assertRegex(form, r'name="temperature" value="0.0"')
        self.assertNotRegex(form, r'name="temperature_not_sent" checked')

    def test_new_and_ocr_forms_start_with_top_p_and_reasoning_effort_not_sent(self):
        page = self.page_with()
        # local-ocr's chat-only fields are hidden and disabled until its role is changed to chat
        ocr_form = self.model_form(page, "local-ocr")
        self.assertRegex(
            ocr_form, r'<input type="checkbox" name="top_p_not_sent" checked disabled>'
        )
        self.assertRegex(ocr_form, r'<select[^>]*name="reasoning_effort"[^>]*disabled>')
        self.assertRegex(ocr_form, r'<option value="" selected>not sent</option>')
        self.assertRegex(ocr_form, r'<input type="checkbox" name="temperature_not_sent" disabled>')
        add_form = page.split('value="add_models"')[1].split("</form>")[0]
        self.assertRegex(add_form, r'name="top_p_not_sent" checked>')
        for key in ("seed", "presence_penalty", "top_k"):
            self.assertRegex(ocr_form, rf'name="{key}_not_sent" checked disabled>')
            self.assertRegex(add_form, rf'name="{key}_not_sent" checked>')
        self.assertRegex(add_form, r'<option value="" selected>not sent</option>')
        self.assertNotRegex(add_form, r'name="temperature_not_sent" checked')

    def test_the_ocr_form_has_no_not_sent_choice(self):
        self.backend()
        self.post(
            action="save_model",
            model="local-ocr",
            role="ocr",
            temperature="0",
            temperature_not_sent="on",
            max_tokens="16384",
            request_timeout="600",
            top_p="0.5",
            top_p_not_sent="on",
            reasoning_effort="high",
            seed="1",
            presence_penalty="0.5",
            top_k_not_sent="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["local-ocr"]["parameters"],
            {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0},
        )

    def test_a_value_with_not_sent_ticked_is_refused_before_sending(self):
        self.backend()
        response = self.post(
            action="save_model",
            model="cloud-chat",
            role="chat",
            temperature="0",
            max_tokens="10",
            top_p="0.9",
            top_p_not_sent="on",
            reasoning_effort="",
        )
        self.assertContains(response, "top_p is both set to 0.9 and ticked as not sent")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_a_seed_penalty_or_top_k_with_not_sent_ticked_is_refused(self):
        self.backend()
        for key, value, shown in (
            ("seed", "0", "0"),
            ("presence_penalty", "0", "0.0"),
            ("top_k", "20", "20"),
        ):
            response = self.save_chat_model(**{key: value})
            self.assertContains(response, f"{key} is both set to {shown} and ticked as not sent")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_a_role_change_to_chat_saves_every_chat_key(self):
        self.backend()
        # what local-ocr's form sends once its role is changed to chat: the chat fields as it started
        self.post(
            action="save_model",
            model="local-ocr",
            role="chat",
            temperature="0",
            max_tokens="16384",
            request_timeout="600",
            top_p="",
            top_p_not_sent="on",
            reasoning_effort="",
            seed_not_sent="on",
            presence_penalty_not_sent="on",
            top_k_not_sent="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["local-ocr"]["parameters"],
            {
                "temperature": 0.0,
                "max_tokens": 16384,
                "use_json_schema": False,
                "top_p": None,
                "reasoning_effort": None,
                "seed": None,
                "presence_penalty": None,
                "top_k": None,
                "request_timeout": 600.0,
            },
        )

    def test_changing_the_role_takes_the_parameters_of_the_new_role(self):
        self.backend()
        self.post(
            action="save_model",
            model="cloud-chat",
            role="ocr",
            temperature="0",
            max_tokens="16384",
            request_timeout="300",
            use_json_schema="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 300.0},
        )

    def test_a_role_change_without_the_new_parameters_shows_the_backends_error(self):
        detail = "model 'cloud-chat' lacks the parameters request_timeout (declare them under its `parameters:`)"
        self.backend({("PUT", "/llm/registry"): (400, {"detail": detail})})
        response = self.post(
            action="save_model", model="cloud-chat", role="ocr", temperature="0", max_tokens="16384"
        )
        saved = self.saved_registry()["models"]["cloud-chat"]
        self.assertEqual(saved["parameters"], {"temperature": 0.0, "max_tokens": 16384})
        self.assertContains(response, "Not saved")
        self.assertContains(response, "lacks the parameters request_timeout")

    def test_an_embedding_model_takes_no_parameters(self):
        self.backend()
        self.post(
            action="save_model",
            model="cloud-chat",
            role="embedding",
            temperature="0",
            max_tokens="5",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"],
            {"provider": "cloud", "role": "embedding"},
        )

    def test_a_role_less_model_has_chat_parameters_or_none(self):
        self.backend()
        # the form's starting choices (every nullable key but temperature not sent) don't count as set
        self.post(
            action="save_model",
            model="cloud-chat",
            role="",
            temperature="",
            max_tokens="",
            top_p_not_sent="on",
            reasoning_effort="",
            seed_not_sent="on",
            presence_penalty_not_sent="on",
            top_k_not_sent="on",
            request_timeout="",
        )
        self.assertEqual(self.saved_registry()["models"]["cloud-chat"], {"provider": "cloud"})
        self.calls.clear()
        self.post(
            action="save_model",
            model="cloud-chat",
            role="",
            temperature="0.2",
            max_tokens="100",
            use_json_schema="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {"temperature": 0.2, "max_tokens": 100, "use_json_schema": True},
        )

    def test_out_of_bounds_parameters_are_refused_before_sending(self):
        self.backend()
        for bad in (
            {"temperature": "2.5", "max_tokens": "10"},
            {"temperature": "-0.1", "max_tokens": "10"},
            {"temperature": "0", "max_tokens": "0"},
            {"temperature": "0", "max_tokens": "1.5"},
            {"temperature": "warm", "max_tokens": "10"},
            {"temperature": "0", "max_tokens": "10", "top_p": "0"},
            {"temperature": "0", "max_tokens": "10", "top_p": "1.1"},
            {"temperature": "0", "max_tokens": "10", "reasoning_effort": "extreme"},
        ):
            response = self.post(action="save_model", model="cloud-chat", role="chat", **bad)
            self.assertContains(response, "Not saved")
        for key, value, reason in (
            ("seed", "-1", "seed must be a whole number of at least 0"),
            ("seed", "1.5", "seed must be a whole number of at least 0"),
            ("seed", "9007199254740993.5", "seed must be a whole number of at least 0"),
            ("top_k", "0.99999999999999999999", "top_k must be a whole number of at least 1"),
            ("top_k", "0", "top_k must be a whole number of at least 1"),
            ("top_k", "2.5", "top_k must be a whole number of at least 1"),
            ("presence_penalty", "-2.1", "presence_penalty must be from -2 to 2"),
            ("presence_penalty", "2.1", "presence_penalty must be from -2 to 2"),
            ("request_timeout", "0", "request_timeout must be more than 0"),
        ):
            response = self.save_chat_model(**{key: value, f"{key}_not_sent": None})
            self.assertContains(response, reason)
        response = self.post(
            action="save_model",
            model="local-ocr",
            role="ocr",
            temperature="0",
            max_tokens="10",
            request_timeout="0",
        )
        self.assertContains(response, "request_timeout must be more than 0")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_inputs_carry_the_bounds(self):
        self.backend()
        response = self.client.get(reverse("models"))
        self.assertContains(response, 'name="temperature"')
        self.assertContains(response, 'min="0" max="2"')
        self.assertContains(response, 'name="max_tokens" min="1" step="1"')
        self.assertContains(response, 'name="seed" min="0" step="1"')
        self.assertContains(response, 'name="presence_penalty" min="-2" max="2" step="any"')
        self.assertContains(response, 'name="top_k" min="1" step="1"')

    def test_add_models_with_the_parameters_of_their_role(self):
        self.backend()
        self.post(
            action="add_models",
            provider="local",
            manual="reader",
            role="ocr",
            temperature="0",
            max_tokens="16384",
            request_timeout="600",
        )
        self.assertEqual(
            self.saved_registry()["models"]["reader"],
            {
                "provider": "local",
                "role": "ocr",
                "parameters": {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0},
            },
        )

    def test_add_models_without_parameters_shows_the_backends_error(self):
        detail = "model 'reader' lacks the parameters temperature, max_tokens, request_timeout"
        self.backend({("PUT", "/llm/registry"): (400, {"detail": detail})})
        response = self.post(action="add_models", provider="local", manual="reader", role="ocr")
        self.assertEqual(
            self.saved_registry()["models"]["reader"], {"provider": "local", "role": "ocr"}
        )
        self.assertContains(response, "lacks the parameters temperature")

    def test_set_and_clear_key(self):
        self.backend()
        response = self.post(action="set_key", name="cloud", api_key="k-123")
        self.assertIn(("PUT", "/llm/providers/cloud/secret", {"api_key": "k-123"}), self.calls)
        self.assertNotContains(response, "k-123")
        self.post(action="clear_key", name="cloud")
        self.assertIn(("DELETE", "/llm/providers/cloud/secret", None), self.calls)

    def test_backend_refusals_are_shown(self):
        self.backend(
            {
                ("PUT", "/llm/registry"): (
                    400,
                    {"detail": "the default chat model 'local-chat' is not a registered model"},
                )
            }
        )
        response = self.post(action="delete_model", model="local-chat")
        self.assertContains(response, "Not saved")
        self.assertContains(response, "is not a registered model")

    def test_a_stale_revision_is_explained(self):
        self.backend({("PUT", "/llm/registry"): (409, {"detail": "llm_models.yaml changed"})})
        response = self.post(action="delete_model", model="cloud-chat")
        self.assertContains(response, "shows the current registry")

    def test_test_new_probes_without_saving(self):
        self.backend(
            {
                ("POST", "/llm/providers/mistral/probe"): (
                    200,
                    {"state": "available", "detail": "", "listed_models": ["m-large"]},
                )
            }
        )
        response = self.post(
            action="test_new", name="mistral", base_url="https://api.mistral.ai/v1", api_key="k"
        )
        self.assertContains(response, "m-large")
        self.assertContains(response, 'value="https://api.mistral.ai/v1"')
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))


class MonitorModelRegistryTest(SimpleTestCase):
    def test_monitor_shows_provider_status_and_links_to_models(self):
        with fake_backend(backend_answers(llm_status=LLM_STATUS)):
            response = self.client.get(reverse("monitor_models"))
        self.assertContains(response, "not configured")
        self.assertContains(response, "set CLOUD_KEY")
        self.assertContains(response, reverse("models"))


class ChatModelPickerTest(SimpleTestCase):
    def backend(self, overrides=None):
        routes = {
            ("GET", "/llm/registry"): (200, REGISTRY_PAYLOAD),
            ("GET", "/pipeline/status"): (200, {"state": "idle"}),
            ("GET", "/analysis/status"): (200, {"state": "idle"}),
            ("GET", "/analysis/runs"): (200, {"runs": [], "count": 0}),
            ("POST", "/pipeline"): (202, {"pipeline_id": "p1", "dois": ["a"], "missing_pdfs": []}),
            **(overrides or {}),
        }
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def test_the_pipeline_form_offers_registered_chat_models_only(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, '<select id="model"')
        self.assertContains(response, "Default (local-chat)")
        self.assertContains(response, '<option value="cloud-chat" disabled>')
        self.assertContains(response, "not configured: no API key")
        self.assertNotContains(response, 'value="local-embed"')
        self.assertNotContains(response, '<input id="model"')
        # The registry is read without probing any Provider.
        self.assertNotIn(("GET", "/llm/status", None), self.calls)

    def test_the_picked_model_is_sent_with_the_pipeline(self):
        self.backend()
        self.client.post(reverse("analysis"), {"action": "start_pipeline", "model": "cloud-chat"})
        body = next(
            json for method, path, json in self.calls if (method, path) == ("POST", "/pipeline")
        )
        self.assertEqual(body["model"], "cloud-chat")

    def test_the_model_parameters_are_prefilled_from_the_default_chat_model(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Model parameters")
        self.assertContains(response, 'name="temperature" value="0.0"')
        self.assertContains(response, 'name="max_tokens" value="2048"')
        # The default model's top_p and reasoning_effort are null: prefilled as not sent.
        self.assertContains(response, 'name="top_p" value=""')
        self.assertContains(
            response, 'name="top_p_not_sent" data-parameter="top_p_not_sent" checked'
        )
        self.assertContains(
            response, 'name="temperature_not_sent" data-parameter="temperature_not_sent">'
        )
        self.assertContains(response, '<select class="input" name="reasoning_effort"')
        self.assertContains(response, '<option value="" selected>not sent</option>')
        # use_json_schema is set only in the registry (spec decision 7).
        self.assertNotContains(response, 'name="use_json_schema"')

    def test_a_set_top_p_and_reasoning_effort_are_prefilled(self):
        registry = json.loads(json.dumps(REGISTRY_PAYLOAD))
        registry["registry"]["models"]["local-chat"]["parameters"].update(
            temperature=None, top_p=0.9, reasoning_effort="high"
        )
        self.backend({("GET", "/llm/registry"): (200, registry)})
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, 'name="top_p" value="0.9"')
        self.assertContains(response, 'name="prefilled_top_p" value="0.9"')
        self.assertContains(response, '<option value="high" selected>high</option>')
        self.assertContains(response, 'name="prefilled_reasoning_effort" value="high"')
        self.assertContains(
            response, 'name="temperature_not_sent" data-parameter="temperature_not_sent" checked'
        )
        self.assertContains(response, 'name="prefilled_temperature_not_sent" value="on"')

    def test_each_chat_model_carries_its_values_for_the_prefill(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        parameters = response.context["chat_models"]["parameters"]
        expected = {
            "temperature": "0.0",
            "temperature_not_sent": False,
            "max_tokens": "2048",
            "top_p": "",
            "top_p_not_sent": True,
            "reasoning_effort": "",
            "seed": "",
            "seed_not_sent": True,
            "presence_penalty": "",
            "presence_penalty_not_sent": True,
            "top_k": "",
            "top_k_not_sent": True,
        }
        self.assertEqual(parameters[""], expected)
        self.assertEqual(parameters["cloud-chat"], expected)
        self.assertNotIn("local-ocr", parameters)
        self.assertContains(response, 'id="chat-model-parameters"')

    def pipeline_body(self, form):
        self.backend()
        self.client.post(reverse("analysis"), {"action": "start_pipeline", **form})
        return next(
            json for method, path, json in self.calls if (method, path) == ("POST", "/pipeline")
        )

    def test_unchanged_model_parameters_are_not_sent(self):
        body = self.pipeline_body(
            {
                "temperature": "0",
                "prefilled_temperature": "0.0",
                "max_tokens": "2048",
                "prefilled_max_tokens": "2048",
            }
        )
        self.assertNotIn("temperature", body)
        self.assertNotIn("max_tokens", body)

    def test_changed_model_parameters_are_sent_as_overrides(self):
        body = self.pipeline_body(
            {
                "temperature": "0.7",
                "prefilled_temperature": "0.0",
                "max_tokens": "2048",
                "prefilled_max_tokens": "2048",
            }
        )
        self.assertEqual(body["temperature"], 0.7)
        self.assertNotIn("max_tokens", body)

    def test_seed_presence_penalty_and_top_k_are_prefilled_and_follow_the_model(self):
        registry = json.loads(json.dumps(REGISTRY_PAYLOAD))
        models = registry["registry"]["models"]
        models["local-chat"]["parameters"].update(seed=0, presence_penalty=0.0)
        models["cloud-chat"]["parameters"].update(seed=7, top_k=20)
        self.backend({("GET", "/llm/registry"): (200, registry)})
        response = self.client.get(reverse("analysis"))
        # 0 is a value, not "not sent".
        for key, value in (("seed", "0"), ("presence_penalty", "0.0")):
            self.assertContains(response, f'name="{key}" value="{value}"')
            self.assertContains(response, f'name="prefilled_{key}" value="{value}"')
            self.assertContains(response, f'name="{key}_not_sent" data-parameter="{key}_not_sent">')
        self.assertContains(response, 'name="top_k" value=""')
        self.assertContains(
            response, 'name="top_k_not_sent" data-parameter="top_k_not_sent" checked'
        )
        # The values the page's script switches the inputs to.
        cloud = response.context["chat_models"]["parameters"]["cloud-chat"]
        self.assertEqual(
            {key: cloud[key] for key in ("seed", "seed_not_sent", "top_k", "top_k_not_sent")},
            {"seed": "7", "seed_not_sent": False, "top_k": "20", "top_k_not_sent": False},
        )
        self.assertTrue(cloud["presence_penalty_not_sent"])
        # request_timeout is set only in the registry (spec decision 7).
        self.assertNotContains(response, 'name="request_timeout"')

    # The form as the default chat model prefills it: temperature 0.0, max_tokens 2048, the
    # others not sent.
    PREFILLED_FORM = {
        "temperature": "0.0",
        "prefilled_temperature": "0.0",
        "prefilled_temperature_not_sent": "",
        "max_tokens": "2048",
        "prefilled_max_tokens": "2048",
        "top_p_not_sent": "on",
        "prefilled_top_p": "",
        "prefilled_top_p_not_sent": "on",
        "reasoning_effort": "",
        "prefilled_reasoning_effort": "",
        "seed_not_sent": "on",
        "prefilled_seed": "",
        "prefilled_seed_not_sent": "on",
        "presence_penalty_not_sent": "on",
        "prefilled_presence_penalty": "",
        "prefilled_presence_penalty_not_sent": "on",
        "top_k_not_sent": "on",
        "prefilled_top_k": "",
        "prefilled_top_k_not_sent": "on",
    }

    def test_an_unchanged_prefill_sends_no_model_parameters(self):
        body = self.pipeline_body(self.PREFILLED_FORM)
        for key in CHAT_PARAMETERS:
            self.assertNotIn(key, body)

    def test_a_seed_and_presence_penalty_of_0_are_sent_as_0(self):
        form = {**self.PREFILLED_FORM, "seed": "0", "presence_penalty": "0"}
        del form["seed_not_sent"], form["presence_penalty_not_sent"]
        body = self.pipeline_body(form)
        self.assertEqual((body["seed"], body["presence_penalty"]), (0, 0))
        self.assertNotIn("top_k", body)

    def test_a_seed_presence_penalty_and_top_k_changed_to_not_sent_are_sent_as_null(self):
        form = {**self.PREFILLED_FORM}
        for key, value in (("seed", "3"), ("presence_penalty", "0.0"), ("top_k", "20")):
            form[f"prefilled_{key}"] = value
            form[f"prefilled_{key}_not_sent"] = ""
        body = self.pipeline_body(form)
        for key in ("seed", "presence_penalty", "top_k"):
            self.assertIn(key, body)
            self.assertIsNone(body[key])

    def test_a_seed_longer_than_a_float_holds_is_compared_exactly(self):
        form = {
            **self.PREFILLED_FORM,
            "seed": "9007199254740993",
            "prefilled_seed": "9007199254740993",
            "prefilled_seed_not_sent": "",
        }
        del form["seed_not_sent"]
        self.assertNotIn("seed", self.pipeline_body(form))
        body = self.pipeline_body({**form, "seed": "9007199254740992"})
        self.assertEqual(body["seed"], 9007199254740992)

    def test_a_changed_top_p_and_reasoning_effort_are_sent_alone(self):
        form = {**self.PREFILLED_FORM, "top_p": "0.9", "reasoning_effort": "high"}
        del form["top_p_not_sent"]
        body = self.pipeline_body(form)
        self.assertEqual(body["top_p"], 0.9)
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertNotIn("temperature", body)
        self.assertNotIn("max_tokens", body)

    def test_a_parameter_changed_to_not_sent_is_sent_as_null(self):
        form = {
            **self.PREFILLED_FORM,
            "temperature_not_sent": "on",
            "prefilled_reasoning_effort": "high",
        }
        del form["temperature"]  # the script disables the number while "not sent" is ticked
        body = self.pipeline_body(form)
        self.assertIn("temperature", body)
        self.assertIsNone(body["temperature"])
        self.assertIn("reasoning_effort", body)
        self.assertIsNone(body["reasoning_effort"])
        self.assertNotIn("top_p", body)

    def test_a_value_ticked_as_not_sent_too_starts_nothing(self):
        self.backend()
        form = {"action": "start_pipeline", **self.PREFILLED_FORM, "top_p": "0.9"}
        response = self.client.post(reverse("analysis"), form, follow=True)
        self.assertContains(response, "top_p is both set to 0.9 and ticked as not sent")
        self.assertNotIn("/pipeline", [path for method, path, _ in self.calls if method == "POST"])

    def test_an_unknown_reasoning_effort_starts_nothing(self):
        self.backend()
        form = {"action": "start_pipeline", **self.PREFILLED_FORM, "reasoning_effort": "huge"}
        response = self.client.post(reverse("analysis"), form, follow=True)
        self.assertContains(response, "reasoning_effort must be one of")
        self.assertNotIn("/pipeline", [path for method, path, _ in self.calls if method == "POST"])

    def test_a_model_parameter_out_of_bounds_starts_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("analysis"),
            {"action": "start_pipeline", "temperature": "3", "prefilled_temperature": "0.0"},
            follow=True,
        )
        self.assertContains(response, "temperature must be from 0 to 2.")
        self.assertNotIn("/pipeline", [path for method, path, _ in self.calls if method == "POST"])

    def test_without_the_registry_the_default_is_still_offered(self):
        routes = {("GET", "/llm/registry"): (502, {"detail": "down"})}
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, []))
        target.start()
        self.addCleanup(target.stop)
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, '<option value="">Default</option>')
        self.assertContains(response, "Registered models unavailable")


def chunk_version(name, size, chunk_set):
    return {
        "name": name,
        "cutter": "window",
        "size": size,
        "overlap": 150,
        "cleanup": False,
        "context": False,
        "chunk_set": chunk_set,
    }


CHUNK_VERSIONS = {
    "default": "window-1200-150",
    "embedding_model": "nomic",
    "embedding_error": None,
    "versions": [
        chunk_version("window-1200-150", 1200, "set-window"),
        chunk_version("small", 600, "set-small"),
    ],
}


def other_set(version, chunk_set, state, chunk_count, embedding_model="nomic"):
    return {
        "chunk_set": chunk_set,
        "chunk_version": version,
        "embedding_model": embedding_model,
        "state": state,
        "chunk_count": chunk_count,
        "indexed_at": "2026-12-20T10:00:00",
        "error": None,
    }


class DocumentPageChunkVersionTest(SimpleTestCase):
    """Two Documents with a pypdf Rendition, both indexed with the default Chunk version; only
    A is indexed with `small`, and B holds a set of another embedding model."""

    def setUp(self):
        first, second = corpus_document(DOI_A), corpus_document(DOI_B)
        first["renditions"]["pypdf"]["other_chunk_sets"] = [
            other_set("small", "set-small", "indexed", 7)
        ]
        second["renditions"]["pypdf"]["other_chunk_sets"] = [
            other_set("small", "set-elsewhere", "indexed", 9, embedding_model="old-embed")
        ]
        self.routes: dict[tuple[str, str], tuple[int, Any]] = {
            ("GET", "/documents"): (200, {"documents": [first, second], "index_error": None}),
            ("GET", "/chunk-versions"): (200, CHUNK_VERSIONS),
            ("POST", "/renditions/index"): (202, {"status": "started"}),
        }
        self.calls = []
        up = {key: service(key) for key in ("ocr", "embed", "neo4j")}
        for target in (
            patch.object(analysis_views.httpx, "Client", FakeBackend(self.routes, self.calls)),
            patch.object(document_views, "_service_health", return_value=up),
        ):
            target.start()
            self.addCleanup(target.stop)

    def page(self, query=""):
        return self.client.get(reverse("documents") + query)

    def started(self, query, **form):
        self.client.post(reverse("documents") + query, {"rendition": "pypdf", **form})
        return [body for method, _, body in self.calls if method == "POST"]

    def test_offers_the_versions_and_shows_the_default_ones_state(self):
        response = self.page()
        self.assertContains(
            response, '<option value="">Default (window-1200-150)</option>', html=True
        )
        self.assertContains(response, '<option value="small"')
        self.assertContains(response, "Index pypdf for 0 that need it")
        self.assertContains(response, "2 extracted · 2 indexed")

    def test_the_incomplete_filter_keeps_the_chosen_version(self):
        documents = self.routes[("GET", "/documents")][1]["documents"]
        documents[0]["possibly_incomplete"] = True
        response = self.page("?chunking=small")
        self.assertContains(response, 'href="?chunking=small&amp;show=incomplete"')

    def test_index_all_that_need_it_counts_for_the_chosen_version(self):
        response = self.page("?chunking=small")
        self.assertContains(response, "Index pypdf for 1 that need it")
        self.assertContains(response, "2 extracted · 1 indexed")
        self.assertContains(response, '<option value="small" selected')

    def test_index_all_that_need_it_starts_the_chosen_version(self):
        started = self.started("?chunking=small", action="index_pending")
        self.assertEqual(
            started,
            [{"rendition": "pypdf", "dois": [DOI_B], "overwrite": True, "chunking": "small"}],
        )

    def test_one_document_is_indexed_with_the_chosen_version_which_stays_chosen(self):
        response = self.client.post(
            reverse("documents") + "?chunking=small",
            {"action": "index", "doi": DOI_B, "rendition": "pypdf"},
        )
        self.assertRedirects(response, reverse("documents") + "?chunking=small")
        body = next(body for method, _, body in self.calls if method == "POST")
        self.assertEqual((body["dois"], body["chunking"]), ([DOI_B], "small"))

    def test_an_unknown_version_starts_nothing_and_says_so(self):
        response = self.client.post(
            reverse("documents") + "?chunking=nope",
            {"action": "index_pending", "rendition": "pypdf"},
            follow=True,
        )
        self.assertContains(response, "No Chunk version &#x27;nope&#x27;", count=1)
        self.assertNotIn("POST", [method for method, _, _ in self.calls])

    def test_lists_every_chunk_set_with_its_state_and_chunk_count(self):
        response = self.page()
        self.assertContains(response, "window-1200-150: indexed, 3 Chunks")
        self.assertContains(response, "small: indexed, 7 Chunks")
        self.assertContains(response, "small (old-embed): indexed, 9 Chunks")

    def test_without_the_versions_the_page_works_with_the_default_and_says_why(self):
        self.routes[("GET", "/chunk-versions")] = (502, {"detail": "chunking.yaml not found"})
        response = self.page()
        self.assertContains(response, "chunking.yaml not found")
        self.assertContains(response, "2 extracted · 2 indexed")

    def test_a_chosen_version_that_cannot_be_looked_up_stays_chosen_and_starts_nothing(self):
        self.routes[("GET", "/chunk-versions")] = (502, {"detail": "chunking.yaml not found"})
        self.assertContains(self.page("?chunking=small"), '<option value="small" selected>')
        self.assertEqual(self.started("?chunking=small", action="index_pending"), [])
        self.assertNotContains(self.page("?chunking=small"), "No Document needs this")

    def test_an_unknown_version_does_not_stop_other_actions(self):
        self.client.post(
            reverse("documents") + "?chunking=gone", {"action": "delete", "doi": DOI_A}
        )
        self.assertIn("DELETE", [method for method, _, _ in self.calls])


class AnalysisChunkVersionTest(SimpleTestCase):
    def backend(self, runs=()):
        routes = {
            ("GET", "/chunk-versions"): (200, CHUNK_VERSIONS),
            ("GET", "/analysis/runs"): (200, {"runs": list(runs)}),
            ("POST", "/pipeline"): (
                400,
                {"detail": "no Chunk version 'nope'; there are: window-1200-150, small"},
            ),
        }
        for run in runs:
            routes[("GET", f"/analysis/runs/{run['id']}/findings")] = (
                200,
                {"run": run, "findings": []},
            )
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def start(self, **form):
        response = self.client.post(
            reverse("analysis"), {"action": "start_pipeline", **form}, follow=True
        )
        body = next(body for method, path, body in self.calls if path == "/pipeline")
        return response, body

    def test_the_start_form_offers_the_versions(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, 'name="chunking"')
        self.assertContains(response, '<option value="small"')

    def test_the_chosen_version_is_sent_only_with_the_retrieval_method(self):
        for form, sent in (
            ({"methods": ["prompted", "retrieval"], "chunking": "small"}, "small"),
            ({"methods": ["prompted"], "chunking": "small"}, None),
            ({"methods": ["retrieval"], "chunking": ""}, None),
        ):
            with self.subTest(form):
                self.backend()
                _, body = self.start(**form)
                self.assertEqual(body.get("chunking"), sent)

    def test_keyword_search_is_off_by_default_and_sent_only_with_the_retrieval_method(self):
        self.backend()
        page = self.client.get(reverse("analysis"))
        self.assertContains(page, '<input type="checkbox" name="keyword_search">')
        for form, sent in (
            ({"methods": ["prompted", "retrieval"], "keyword_search": "on"}, True),
            ({"methods": ["prompted"], "keyword_search": "on"}, None),
            ({"methods": ["retrieval"]}, None),
        ):
            with self.subTest(form):
                self.backend()
                _, body = self.start(**form)
                self.assertEqual(body.get("keyword_search"), sent)

    def test_an_unknown_version_shows_the_backends_message(self):
        self.backend()
        response, _ = self.start(chunking="nope")
        self.assertContains(response, "no Chunk version &#x27;nope&#x27;; there are: window")

    def test_the_run_list_and_run_page_show_the_version(self):
        for run, shown in (
            (scoped_run("r1", "corpus", method="retrieval", chunk_version="small"), "small"),
            (scoped_run("r2", "corpus", method="retrieval"), "not recorded"),
            (scoped_run("r3", "corpus"), "-"),
            (
                scoped_run(
                    "r4", "corpus", method="retrieval", chunk_version="small", keyword_search=True
                ),
                "small, keyword search",
            ),
        ):
            with self.subTest(run["id"]):
                self.backend([run])
                listed = self.client.get(reverse("analysis"))
                self.assertContains(listed, f'<td class="chunk-version">{shown}</td>')
                page = self.client.get(reverse("analysis_run", args=[run["id"]]))
                self.assertContains(page, f'<span class="kv-value chunk-version">{shown}</span>')


PROMPT_SET_VERSIONS = {
    "overpotential": [(2, "2026-12-20T17:27:51+00:00", "seeded from config/prompts")],
    "activation_energy": [(2, "2026-12-20T17:27:51+00:00", None)],
    "stability": [
        (3, "2026-12-22T09:05:00+00:00", "shorter <examples>"),
        (2, "2026-12-20T17:27:51+00:00", None),
        (1, "2026-12-19T08:00:00+00:00", "first"),
    ],
    "economic_viability": [(2, "2026-12-20T17:27:51+00:00", None)],
}


class AnalysisPromptSetVersionTest(SimpleTestCase):
    """The start form's choice of a Prompt Set Version per Property."""

    def backend(self, overrides=None):
        routes: dict[tuple[str, str], tuple[int, Any]] = {
            ("GET", f"/prompt-sets/{prop}/versions"): (
                200,
                {
                    "property": prop,
                    "versions": [
                        {
                            "property": prop,
                            "number": number,
                            "tag": f"v{number}+abc",
                            "created_at": created_at,
                            "note": note,
                        }
                        for number, created_at, note in versions
                    ],
                },
            )
            for prop, versions in PROMPT_SET_VERSIONS.items()
        }
        routes[("POST", "/pipeline")] = (202, {"pipeline_id": "p1", "dois": ["a"]})
        routes.update(overrides or {})
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def options(self, response, prop):
        """The dropdown's options as (value, text)."""
        html = response.content.decode()
        select = found(rf'<select[^>]* name="prompt_number_{prop}".*?</select>', html, re.DOTALL)
        return re.findall(r'<option value="(\d*)">(.*?)</option>', select[0])

    def test_each_property_lists_its_versions_newest_first_with_the_latest_preselected(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertEqual(
            self.options(response, "stability"),
            [
                ("", "Latest (v3) · 2026-12-22 09:05 · shorter &lt;examples&gt;"),
                ("2", "v2 · 2026-12-20 17:27"),
                ("1", "v1 · 2026-12-19 08:00 · first"),
            ],
        )
        for prop in ("overpotential", "activation_energy", "economic_viability"):
            self.assertEqual(len(self.options(response, prop)), 1)

    def start(self, **form):
        """The pipeline body the form sends, None when nothing is started, and the page after."""
        response = self.client.post(
            reverse("analysis"), {"action": "start_pipeline", **form}, follow=True
        )
        bodies = [body for method, path, body in self.calls if path == "/pipeline"]
        return (bodies[0] if bodies else None), response

    def test_only_a_chosen_older_version_is_sent(self):
        self.backend()
        untouched = {f"prompt_number_{prop}": "" for prop in PROMPT_SET_VERSIONS}
        chosen = {"properties": list(PROMPT_SET_VERSIONS), "prompt_number_stability": "2"}
        body, _ = self.start(**untouched | chosen)
        self.assertEqual(body["prompt_numbers"], {"stability": 2})

    def test_an_untouched_form_sends_no_prompt_numbers(self):
        self.backend()
        body, _ = self.start(
            properties=list(PROMPT_SET_VERSIONS),
            **{f"prompt_number_{prop}": "" for prop in PROMPT_SET_VERSIONS},
        )
        self.assertEqual(len(body["properties"]), 4)
        self.assertNotIn("prompt_numbers", body)

    def test_the_version_of_an_unticked_property_is_not_sent(self):
        self.backend()
        body, _ = self.start(
            properties=["overpotential", "activation_energy"],
            prompt_number_activation_energy="1",
            prompt_number_stability="2",
        )
        self.assertEqual(body["prompt_numbers"], {"activation_energy": 1})

    def test_with_no_property_ticked_no_version_is_sent(self):
        self.backend()
        body, _ = self.start(prompt_number_stability="2")
        self.assertNotIn("prompt_numbers", body)

    def test_a_version_that_is_not_a_number_starts_nothing(self):
        self.backend()
        body, response = self.start(properties=["stability"], prompt_number_stability="two")
        self.assertIsNone(body)
        self.assertContains(
            response, "Stability: &#x27;two&#x27; is not a Prompt Set Version number."
        )

    def test_versions_that_cannot_be_loaded_say_why_and_leave_the_latest(self):
        self.backend(
            {
                ("GET", "/prompt-sets/stability/versions"): (
                    503,
                    {"detail": "Neo4j cannot be reached"},
                )
            }
        )
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Neo4j cannot be reached", count=1)
        self.assertEqual(self.options(response, "stability"), [("", "Latest")])
        self.assertEqual(len(self.options(response, "overpotential")), 1)
        body, _ = self.start(properties=["stability"], prompt_number_stability="")
        self.assertNotIn("prompt_numbers", body)

    def test_the_versions_are_loaded_while_the_runs_are(self):
        # Without Neo4j both take until the timeout; one after the other doubles the wait.
        # The barrier breaks unless the runs and all four Properties are asked for at once.
        all_asked = threading.Barrier(5, timeout=2)

        def handler(request):
            if request.url.path.startswith(("/prompt-sets/", "/analysis/runs")):
                all_asked.wait()
            return httpx.Response(200, json={})

        with fake_backend(handler):
            context = self.client.get(reverse("analysis")).context
        self.assertIsNone(context["runs_error"])
        self.assertEqual([prop["error"] for prop in context["prompt_set_versions"]], [None] * 4)

    def test_a_property_without_a_prompt_set_says_so(self):
        self.backend({("GET", "/prompt-sets/stability/versions"): (200, {"versions": []})})
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "No Prompt Set yet", count=1)
        self.assertEqual(self.options(response, "stability"), [("", "Latest")])

    def test_a_refused_start_shows_the_backends_message(self):
        self.backend(
            {("POST", "/pipeline"): (404, {"detail": "stability has no Prompt Set Version 9"})}
        )
        _, response = self.start(properties=["stability"], prompt_number_stability="9")
        self.assertContains(response, "stability has no Prompt Set Version 9")


class TrialChunkVersionTest(PromptsBackendTestCase):
    TRIAL_RESULT = PromptsPageTest.TRIAL_RESULT

    def trial(self, method, **form):
        self.backend(
            {
                ("GET", "/chunk-versions"): (200, CHUNK_VERSIONS),
                ("POST", "/analysis/trial"): (
                    200,
                    self.TRIAL_RESULT
                    | {"method": method, "chunk_version": "small", "keyword_search": bool(form)},
                ),
            }
        )
        response = self.client.post(
            reverse("prompt_set_trial", args=["stability"]),
            {"doi": "10.1/a", "rendition": "ocr", "method": method, "chunking": "small"} | form,
        )
        return response, next(body for m, _, body in self.calls if m == "POST")

    def test_a_retrieval_trial_sends_the_chosen_version_and_keeps_it_chosen(self):
        response, body = self.trial("retrieval")
        self.assertEqual(body["chunking"], "small")
        self.assertContains(response, '<option value="small" selected')

    def test_a_retrieval_trial_sends_keyword_search_only_when_ticked_and_keeps_it_ticked(self):
        response, body = self.trial("retrieval", keyword_search="on")
        self.assertIs(body["keyword_search"], True)
        self.assertContains(response, 'name="keyword_search" checked>')
        self.assertContains(response, "· small, keyword search</span>")
        response, body = self.trial("retrieval")
        self.assertNotIn("keyword_search", body)
        self.assertContains(response, 'name="keyword_search">')
        self.assertContains(response, "· small</span>")

    def test_a_prompted_trial_sends_no_keyword_search(self):
        _, body = self.trial("prompted", keyword_search="on")
        self.assertNotIn("keyword_search", body)

    def test_a_prompted_trial_sends_no_version(self):
        _, body = self.trial("prompted")
        self.assertNotIn("chunking", body)
