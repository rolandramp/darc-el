import json
from unittest.mock import patch

import httpx
from django.http import QueryDict
from django.test import SimpleTestCase
from django.urls import reverse

from webapp import analysis_views

RUN = {
    "id": "run1",
    "method": "prompted",
    "rendition": "ocr",
    "model": "ministral",
    "settings": "pages;back_matter_cut",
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
FINDING = {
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


class FakeBackend:
    """Stands in for httpx.Client; answers by method and path."""

    def __init__(self, routes, calls):
        self.routes = routes
        self.calls = calls

    def __call__(self, timeout=None):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def request(self, method, url, **kwargs):
        path = httpx.URL(url).raw_path.decode()
        self.calls.append((method, path, kwargs.get("json")))
        status, body = self.routes.get((method, path.split("?")[0]), (404, {"detail": "nope"}))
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

    def test_page_lists_runs(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Property Analysis")
        self.assertContains(response, reverse("analysis_run", args=["run1"]))
        self.assertContains(response, "prompted/ocr")
        self.assertNotContains(response, 'http-equiv="refresh"')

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
                "dois": "10.1/a\n10.1/b",
            },
        )
        self.assertRedirects(response, reverse("analysis"), fetch_redirect_response=False)
        method, path, body = next(c for c in self.calls if c[1] == "/pipeline")
        self.assertEqual(body["methods"], ["retrieval"])
        self.assertEqual(body["renditions"], ["ocr", "pypdf"])
        self.assertEqual(body["dois"], ["10.1/a", "10.1/b"])
        self.assertTrue(body["benchmark"])
        self.assertFalse(body["overwrite_findings"])
        page = self.client.get(reverse("analysis"))
        self.assertContains(page, "Pipeline p1 started for 1 Documents. No PDF for: b.")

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

    def test_benchmark_without_selection_asks_for_latest(self):
        self.backend()
        self.client.post(reverse("analysis"), {"action": "benchmark"})
        body = next(c for c in self.calls if c[1] == "/benchmark")[2]
        self.assertEqual(body, {"run_ids": None})

    def test_run_page_shows_findings_with_evidence(self):
        self.backend()
        response = self.client.get(reverse("analysis_run", args=["run1"]))
        self.assertContains(response, "S-FeCo")
        self.assertContains(response, "η = 310 mV")
        self.assertContains(response, "p5")
        response = self.client.get(reverse("analysis_run", args=["run1"]) + "?property=stability")
        self.assertContains(response, "No Findings for this Property")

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
