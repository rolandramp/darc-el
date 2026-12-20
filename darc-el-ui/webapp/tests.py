import json
from unittest.mock import patch

import httpx
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.http import QueryDict
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from webapp import analysis_views, document_views, health, views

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

    def test_benchmark_groups_are_labelled_by_all_their_dimensions(self):
        new = {
            **ROW, "model": "ministral", "temperature": 0.0, "max_tokens": 2048,
            "top_p": None, "reasoning_effort": "high",
        }
        old = {**ROW, "run_id": "run0", "model": "ministral", "temperature": None, "max_tokens": None}
        self.backend({("POST", "/benchmark"): (200, {**REPORT, "rows": [new, old]})})
        response = self.client.post(
            reverse("analysis"), {"action": "benchmark", "run_ids": ["run1", "run0"]}
        )
        html = response.content.decode()
        table = html[html.index('id="benchmark"') :]
        for header in ("Model", "Temperature", "Max tokens", "Top P", "Reasoning effort"):
            self.assertIn(f"<th>{header}</th>", table)
        self.assertIn(
            '<td class="wrap">ministral</td><td class="temperature">0.0</td><td class="max-tokens">2048</td>'
            '<td class="top-p">–</td><td class="reasoning-effort">high</td>',
            table,
        )
        # Runs stored before the values were recorded are their own group, all "?".
        self.assertIn(
            '<td class="wrap">ministral</td><td class="temperature">?</td><td class="max-tokens">?</td>'
            '<td class="top-p">?</td><td class="reasoning-effort">?</td>',
            table,
        )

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


def corpus_document(doi, pypdf=("exists", "indexed"), ocr=("missing", "not_indexed")):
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
        "renditions": {"pypdf": rendition(*pypdf), "ocr": rendition(*ocr)},
    }


DOI_A = "10.1002/adfm.202107862"
DOI_B = "10.1039/d3mh02090h"


def service(name, state="up"):
    return health.ServiceHealth(name, "http://x", None, state, "detail")


GROUND_TRUTH_STATUS = {
    "path": "/app/data/ground_truth/ground_truth.xlsx",
    "present": True,
    "current": {"uploaded_at": "2026-12-10T09:00:00+00:00", "size_bytes": 1000},
    "previous": {"uploaded_at": "2026-12-01T09:00:00+00:00", "size_bytes": 900},
    "error": None,
    "paper_count": 27,
    "row_count": 80,
    "covered_properties": ["overpotential", "stability"],
    "orphan_rows": [3],
    "unparsed_cell_count": 2,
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
            ("GET", "/renditions/index/status"): (200, {"state": "idle", "message": "No Indexing."}),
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
                {"doi": DOI_A, "renditions_removed": ["pypdf"], "chunks_removed": 3, "chunk_error": None},
            ),
            ("GET", f"/documents/{DOI_A}/renditions/ocr"): (200, "# Page text\n\n## Page 1\n"),
            ("GET", "/ground-truth"): (200, GROUND_TRUTH_STATUS),
            ("PUT", "/ground-truth"): (200, {**GROUND_TRUTH_STATUS, "paper_count": 9}),
            ("POST", "/ground-truth/restore"): (200, GROUND_TRUTH_STATUS),
            ("DELETE", "/ground-truth"): (
                200,
                {"removed": ["ground_truth.xlsx", "ground_truth.previous.xlsx"]},
            ),
            ("GET", "/ground-truth/file"): (200, "workbook bytes"),
        }
        routes.update(overrides or {})
        self.calls = []
        for target in (
            patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls)),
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
        response = self.client.get(reverse("document"))
        content = response.content.decode()
        self.assertContains(response, DOI_A)
        self.assertIn("stale", content)
        self.assertIn("Re-extract", content)
        self.assertIn("Re-index", content)
        self.assertIn(reverse("rendition", args=["pypdf", DOI_A]), content)
        self.assertNotIn('http-equiv="refresh"', content)

    def test_shows_readiness_per_rendition_without_calling_corpus(self):
        self.backend()
        response = self.client.get(reverse("document"))
        self.assertContains(response, "2 extracted · 1 indexed")
        self.assertContains(response, "0 extracted · 0 indexed")
        self.assertNotIn(("GET", "/corpus"), [(m, p) for m, p, _ in self.calls])

    def test_lists_documents_not_ready_with_delete(self):
        failed = corpus_document(DOI_B, pypdf=("exists", "stale"), ocr=("failed", "not_indexed"))
        failed["renditions"]["ocr"]["extraction"]["error"] = "OCR server timed out"
        listing = {"documents": [corpus_document(DOI_A), failed], "count": 2, "index_error": None}
        self.backend({("GET", "/documents"): (200, listing)})
        content = self.client.get(reverse("document")).content.decode()
        self.assertIn("Documents not ready", content)
        not_ready = content.split("Documents not ready", 1)[1]
        self.assertIn("OCR server timed out", not_ready)
        self.assertEqual(not_ready.count(f'<td class="nowrap">{DOI_B}</td>'), 2)
        self.assertNotIn(f'<td class="nowrap">{DOI_A}</td>', not_ready.split("</table>")[0])
        self.assertIn('name="action" value="delete"', not_ready)

    def test_failed_extraction_is_not_counted_as_indexed_and_failed_indexing_is_listed(self):
        document = corpus_document(DOI_A, pypdf=("exists", "failed"), ocr=("failed", "indexed"))
        document["renditions"]["pypdf"]["indexing"]["error"] = "Neo4j write failed"
        listing = {"documents": [document], "count": 1, "index_error": "Neo4j is down"}
        self.backend({("GET", "/documents"): (200, listing)})
        content = self.client.get(reverse("document")).content.decode()
        readiness, not_ready = content.split("Documents not ready", 1)
        self.assertIn("1 extracted · 0 indexed", readiness)
        self.assertIn("0 extracted · 0 indexed", readiness)
        self.assertIn("Indexing states unknown: Neo4j is down", readiness)
        self.assertIn("Neo4j write failed", not_ready)
        self.assertIn("<td>indexing</td>", not_ready)
        self.assertIn("<td>extraction</td>", not_ready)

    def test_no_documents_not_ready_card_when_all_are_fine(self):
        self.backend({("GET", "/documents"): (200, {"documents": [corpus_document(DOI_A)]})})
        self.assertNotContains(self.client.get(reverse("document")), "Documents not ready")

    def test_ocr_actions_are_disabled_when_the_ocr_server_is_down(self):
        self.backend(health_state="not running")
        content = self.client.get(reverse("document")).content.decode()
        self.assertIn("OCR Server is not running", content)

    def test_busy_job_disables_actions_and_reloads(self):
        self.backend({("GET", "/renditions/index/status"): (200, {"state": "running", "done": 1})})
        content = self.client.get(reverse("document")).content.decode()
        self.assertIn('http-equiv="refresh"', content)
        self.assertIn("Indexing is running", content)

    def test_extract_one_rendition(self):
        self.backend()
        response = self.client.post(
            reverse("document"),
            {"action": "extract", "doi": DOI_A, "rendition": "ocr", "overwrite": "1"},
        )
        self.assertRedirects(response, reverse("document"), fetch_redirect_response=False)
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A], "methods": ["ocr"], "overwrite": True}],
        )

    def test_extract_pending_picks_missing_and_failed(self):
        self.backend()
        self.client.post(reverse("document"), {"action": "extract_pending", "rendition": "ocr"})
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A, DOI_B], "methods": ["ocr"], "overwrite": False}],
        )

    def ocr_registry(self):
        registry = {**REGISTRY, "default_ocr_model": "local-ocr"}
        return {("GET", "/llm/registry"): (200, {**REGISTRY_PAYLOAD, "registry": registry})}

    def test_ocr_model_parameters_are_prefilled_from_the_default_ocr_model(self):
        self.backend(self.ocr_registry())
        response = self.client.get(reverse("document"))
        self.assertContains(response, "Model parameters")
        self.assertContains(response, "local-ocr")
        self.assertContains(response, 'name="temperature" value="0.0"')
        self.assertContains(response, 'name="max_tokens" value="16384"')
        self.assertContains(response, 'name="request_timeout" value="600.0"')

    def test_without_the_registry_the_ocr_parameters_are_blank_and_say_why(self):
        self.backend()
        response = self.client.get(reverse("document"))
        self.assertContains(response, 'name="max_tokens" value=""')
        self.assertContains(response, "OCR model parameters unavailable")

    def test_changed_ocr_parameters_are_sent_with_the_extraction(self):
        self.backend()
        self.client.post(
            reverse("document"),
            {
                "action": "extract_pending",
                "rendition": "ocr",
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
                    "methods": ["ocr"],
                    "overwrite": False,
                    "max_tokens": 32000,
                    "request_timeout": 900.0,
                }
            ],
        )

    def test_ocr_parameters_are_not_sent_for_pypdf(self):
        self.backend()
        self.client.post(
            reverse("document"),
            {"action": "extract", "doi": DOI_A, "rendition": "pypdf", "max_tokens": "5"},
        )
        self.assertEqual(
            self.posted("POST", "/extract/batch"),
            [{"dois": [DOI_A], "methods": ["pypdf"], "overwrite": False}],
        )

    def test_an_ocr_parameter_out_of_bounds_starts_nothing(self):
        self.backend()
        response = self.client.post(
            reverse("document"),
            {"action": "extract", "doi": DOI_A, "rendition": "ocr", "request_timeout": "0"},
            follow=True,
        )
        self.assertContains(response, "request_timeout must be more than 0 seconds.")
        self.assertEqual(self.posted("POST", "/extract/batch"), [])

    def test_index_pending_picks_stale_and_not_indexed_with_overwrite(self):
        self.backend()
        self.client.post(reverse("document"), {"action": "index_pending", "rendition": "pypdf"})
        self.assertEqual(
            self.posted("POST", "/renditions/index"),
            [{"rendition": "pypdf", "dois": [DOI_B], "overwrite": True}],
        )

    def test_upload_reports_each_file(self):
        self.backend()
        upload = SimpleUploadedFile("a.pdf", b"%PDF-1.7", content_type="application/pdf")
        response = self.client.post(
            reverse("document"),
            {"action": "upload", "files": [upload], "extract": ["pypdf"]},
            follow=True,
        )
        self.assertContains(response, "stored as Document 10.1/a")
        self.assertContains(response, "b.pdf: not a DOI")
        self.assertContains(response, "Text Extraction (pypdf) started.")

    def test_delete(self):
        self.backend()
        response = self.client.post(
            reverse("document"), {"action": "delete", "doi": DOI_A}, follow=True
        )
        self.assertContains(response, "Its Property Findings are kept.")

    def test_conflict_is_shown(self):
        self.backend({("POST", "/extract/batch"): (409, {"detail": "Indexing is running"})})
        response = self.client.post(
            reverse("document"),
            {"action": "extract", "doi": DOI_A, "rendition": "pypdf"},
            follow=True,
        )
        self.assertContains(response, "Indexing is running")

    def test_ground_truth_card_shows_status_and_actions(self):
        self.backend()
        content = self.client.get(reverse("document")).content.decode()
        self.assertIn("27 papers", content)
        self.assertIn("80 material rows", content)
        self.assertIn("overpotential, stability", content)
        self.assertIn("Rows above the first DOI are ignored: 3", content)
        self.assertIn("Restore previous", content)
        self.assertIn(reverse("ground_truth_download"), content)
        self.assertIn(">Replace<", content)

    def test_ground_truth_card_without_a_file(self):
        absent = {"path": "/x.xlsx", "present": False, "current": None, "previous": None}
        self.backend({("GET", "/ground-truth"): (200, absent)})
        content = self.client.get(reverse("document")).content.decode()
        self.assertIn("Benchmarks are unavailable", content)
        self.assertNotIn("Restore previous", content)
        self.assertNotIn(reverse("ground_truth_download"), content)
        self.assertIn(">Upload<", content)

    def test_ground_truth_upload(self):
        self.backend()
        upload = SimpleUploadedFile("Literature_search.xlsx", b"PK\x03\x04data")
        response = self.client.post(
            reverse("document"),
            {"action": "ground_truth_upload", "ground_truth": upload},
            follow=True,
        )
        self.assertContains(response, "Literature_search.xlsx stored as the Ground Truth: 9 papers")
        self.assertContains(response, "kept as the previous one")

    def test_rejected_ground_truth_upload_keeps_the_current_one(self):
        self.backend({("PUT", "/ground-truth"): (400, {"detail": "missing column 'doi'"})})
        upload = SimpleUploadedFile("bad.xlsx", b"PK")
        response = self.client.post(
            reverse("document"),
            {"action": "ground_truth_upload", "ground_truth": upload},
            follow=True,
        )
        self.assertContains(response, "the current one stays")
        self.assertContains(response, "missing column")

    def test_ground_truth_restore_and_delete(self):
        self.backend()
        response = self.client.post(
            reverse("document"), {"action": "ground_truth_restore"}, follow=True
        )
        self.assertContains(response, "Previous Ground Truth restored")
        response = self.client.post(
            reverse("document"), {"action": "ground_truth_delete"}, follow=True
        )
        self.assertContains(response, "ground_truth.previous.xlsx")
        self.assertContains(response, "Property Findings are kept")

    def test_ground_truth_download(self):
        self.backend()
        response = self.client.get(reverse("ground_truth_download"))
        self.assertEqual(response.content, b"workbook bytes")
        self.assertIn("ground_truth.xlsx", response["Content-Disposition"])

    def test_ground_truth_download_when_missing(self):
        self.backend({("GET", "/ground-truth/file"): (404, {"detail": "No Ground Truth"})})
        response = self.client.get(reverse("ground_truth_download"))
        self.assertEqual(response.status_code, 404)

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


class ServiceHealthTest(SimpleTestCase):
    def transport(self, handler):
        real_client = httpx.Client

        def client(timeout=None):
            return real_client(transport=httpx.MockTransport(handler), timeout=timeout)

        target = patch.object(health.httpx, "Client", client)
        target.start()
        self.addCleanup(target.stop)

    def langfuse_check(self):
        return self.check_named("Langfuse (tracing)")

    def test_classifies_each_service(self):
        checks = [
            health.ServiceCheck("Up", "http://up/health"),
            health.ServiceCheck("Loading", "http://loading/health", profile="gpu"),
            health.ServiceCheck("Down", "http://down/health"),
            health.ServiceCheck("Gone", "http://gone/health"),
            health.ServiceCheck("Optional", "http://optional/health", profile="ocr"),
        ]

        def handler(request):
            host = request.url.host
            if host == "up":
                return httpx.Response(200, json={"status": "ok"})
            if host == "loading":
                return httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})
            if host == "down":
                return httpx.Response(500, text="boom")
            raise httpx.ConnectError("refused", request=request)

        self.transport(handler)
        results = {r.name: r for r in health.check_all(checks)}
        self.assertEqual(results["Up"].state, "up")
        self.assertEqual(results["Up"].badge, "status-ok")
        self.assertEqual(results["Loading"].state, "loading")
        self.assertEqual(results["Loading"].detail, "Loading model")
        self.assertEqual(results["Down"].state, "down")
        self.assertIn("boom", results["Down"].detail)
        self.assertEqual(results["Gone"].state, "unreachable")
        self.assertEqual(results["Gone"].badge, "status-fail")
        self.assertEqual(results["Optional"].state, "not running")
        self.assertIn("--profile ocr", results["Optional"].detail)

    def test_langfuse_is_an_optional_service(self):
        langfuse = self.langfuse_check()
        self.assertEqual(langfuse.name, "Langfuse (tracing)")
        self.assertEqual(langfuse.url, settings.SERVICE_HEALTH_URLS["langfuse"])
        self.assertEqual(langfuse.profile, "langfuse")

    def test_healthy_langfuse_is_up_with_its_version(self):
        self.transport(lambda request: httpx.Response(200, json={"status": "OK", "version": "3.2.1"}))
        [result] = health.check_all([self.langfuse_check()])
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "3.2.1")

    def check_named(self, name):
        return next(c for c in health.configured_checks() if c.name == name)

    def test_stopped_chat_llm_names_the_llamacpp_compose_profile(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        self.transport(refuse)
        [result] = health.check_all([self.check_named("Chat LLM (llama.cpp)")])
        self.assertEqual(result.state, "not running")
        self.assertEqual(result.detail, "Optional; start with --profile llamacpp")

    def test_neo4j_reports_its_version_from_the_discovery_document(self):
        self.transport(
            lambda request: httpx.Response(200, json={"neo4j_version": "5.26.0", "neo4j_edition": "community"})
        )
        [result] = health.check_all([self.check_named("Neo4j Knowledge Graph")])
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "5.26.0")

    def test_llamacpp_servers_report_build_info_from_props(self):
        names = ["Embedding Server (llama.cpp)", "Chat LLM (llama.cpp)", "OCR Server (llama.cpp)"]
        checks = [self.check_named(name) for name in names]
        builds = {
            str(httpx.URL(check.url).copy_with(path="/props")): f"b6123-{i}" for i, check in enumerate(checks)
        }

        def handler(request):
            if str(request.url) in builds:
                return httpx.Response(200, json={"build_info": builds[str(request.url)]})
            return httpx.Response(200, json={"status": "ok"})

        self.transport(handler)
        results = health.check_all(checks)
        self.assertEqual([r.state for r in results], ["up"] * 3)
        self.assertEqual([r.version for r in results], ["b6123-0", "b6123-1", "b6123-2"])

    def test_ollama_reports_its_version_from_api_version(self):
        def handler(request):
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.12.3"})
            return httpx.Response(200, text="Ollama is running")

        self.transport(handler)
        [result] = health.check_all([self.check_named("Ollama")])
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "0.12.3")

    def test_ollama_version_url_resolves_against_a_base_url_without_slash(self):
        def handler(request):
            if str(request.url) == "http://ollama:11434/api/version":
                return httpx.Response(200, json={"version": "0.12.3"})
            return httpx.Response(200, text="Ollama is running")

        self.transport(handler)
        with override_settings(
            SERVICE_HEALTH_URLS={**settings.SERVICE_HEALTH_URLS, "ollama": "http://ollama:11434"}
        ):
            [result] = health.check_all([self.check_named("Ollama")])
        self.assertEqual(result.version, "0.12.3")

    def test_failing_props_request_leaves_llamacpp_up_without_version(self):
        def handler(request):
            if request.url.path == "/props":
                return httpx.Response(500, text="boom")
            return httpx.Response(200, json={"status": "ok"})

        self.transport(handler)
        [result] = health.check_all([self.check_named("Embedding Server (llama.cpp)")])
        self.assertEqual(result.state, "up")
        self.assertEqual(result.detail, "HTTP 200")
        self.assertIsNone(result.version)

    def test_failing_version_request_leaves_service_up_without_version(self):
        failures = {
            "connection error": None,
            "non-2xx": httpx.Response(404, text="not found"),
            "bad json": httpx.Response(200, text="<html>"),
            "missing field": httpx.Response(200, json={"other": "x"}),
        }
        current = {}

        def handler(request):
            if request.url.path == "/api/version":
                if current["response"] is None:
                    raise httpx.ConnectError("refused", request=request)
                return current["response"]
            return httpx.Response(200, text="Ollama is running")

        self.transport(handler)
        for label, version_response in failures.items():
            with self.subTest(label):
                current["response"] = version_response
                [result] = health.check_all([self.check_named("Ollama")])
                self.assertEqual(result.state, "up")
                self.assertEqual(result.detail, "HTTP 200")
                self.assertIsNone(result.version)

    def test_no_version_request_unless_service_is_up(self):
        def loading(request):
            return httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})

        def down(request):
            return httpx.Response(500, text="boom")

        def refused(request):
            raise httpx.ConnectError("refused", request=request)

        def timeout(request):
            raise httpx.ReadTimeout("slow", request=request)

        cases = [
            ("loading", loading, "Chat LLM (llama.cpp)"),
            ("down", down, "Ollama"),
            ("not running", refused, "Ollama"),
            ("unreachable", refused, "Embedding Server (llama.cpp)"),
            ("unreachable", timeout, "OCR Server (llama.cpp)"),
        ]
        current = {}
        paths = []

        def handler(request):
            paths.append(request.url.path)
            return current["respond"](request)

        self.transport(handler)
        for state, respond, name in cases:
            with self.subTest(state=state, service=name):
                current["respond"] = respond
                paths.clear()
                [result] = health.check_all([self.check_named(name)])
                self.assertEqual(result.state, state)
                self.assertIsNone(result.version)
                self.assertEqual(len(paths), 1)

    def test_strata_reports_no_version(self):
        self.transport(lambda request: httpx.Response(200, json={"status": "ok", "version": "1.0"}))
        [result] = health.check_all([self.check_named("Chat LLM (Strata)")])
        self.assertEqual(result.state, "up")
        self.assertIsNone(result.version)

    def test_langfuse_without_its_profile_is_not_running(self):
        def refused(request):
            raise httpx.ConnectError("refused", request=request)

        self.transport(refused)
        [result] = health.check_all([self.langfuse_check()])
        self.assertEqual(result.state, "not running")
        self.assertEqual(result.badge, "status-warn")
        self.assertIn("--profile langfuse", result.detail)

    def test_monitor_page_links_to_langfuse_ui(self):
        self.transport(lambda request: httpx.Response(200, json={"status": "ok"}))
        with (
            override_settings(LANGFUSE_UI_URL="http://langfuse.example:3000"),
            patch.object(views.httpx, "Client", health.httpx.Client),
        ):
            response = self.client.get(reverse("monitor"))
        self.assertContains(
            response,
            '<a href="http://langfuse.example:3000" target="_blank" rel="noopener">Open Langfuse</a>',
            html=True,
        )

    def test_monitor_page_lists_all_services(self):
        def handler(request):
            if request.url.path == "/llm/status":
                return httpx.Response(200, json={"providers": {}, "models": {}})
            if request.url.port == 8201:
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(200, json={"status": "ok"})

        self.transport(handler)
        with patch.object(views.httpx, "Client", health.httpx.Client):
            response = self.client.get(reverse("monitor"))
        for check in health.configured_checks():
            self.assertContains(response, check.name)
        self.assertContains(response, "8 / 9 up")
        self.assertContains(response, "unreachable")


class VersionDisplayTest(SimpleTestCase):
    transport = ServiceHealthTest.transport

    def monitor_page(self, handler):
        self.transport(handler)
        with patch.object(views.httpx, "Client", health.httpx.Client):
            return self.client.get(reverse("monitor"))

    def test_ui_row_is_up_with_ui_version(self):
        response = self.monitor_page(lambda request: httpx.Response(200, json={"status": "ok"}))
        ui = next(s for s in response.context["services"] if s.name == health.ui_health().name)
        self.assertEqual((ui.state, ui.badge, ui.version), ("up", "status-ok", settings.UI_VERSION))
        self.assertRegex(settings.UI_VERSION, r"^\d+\.\d+\.\d+")
        self.assertContains(response, "9 / 9 up")

    def test_versions_appear_only_in_the_service_table(self):
        def handler(request):
            if request.url.path == "/health" and request.url.port == 8000:
                return httpx.Response(200, json={"status": "ok", "version": "9.8.7"})
            return httpx.Response(200, json={"status": "ok"})

        response = self.monitor_page(handler)
        self.assertNotContains(response, "UI version")
        self.assertNotContains(response, "Backend version")
        self.assertContains(response, "9.8.7", count=1)
        self.assertContains(response, settings.UI_VERSION, count=1)

    def test_ui_row_stays_up_when_every_probe_fails(self):
        def handler(request):
            raise httpx.ConnectError("refused", request=request)

        response = self.monitor_page(handler)
        self.assertContains(response, "1 / 9 up")


PROMPT_SET = {
    "property": "stability",
    "version": 2,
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
PROMPT_FILE = {
    "property": "stability",
    "revision": "rev1",
    "version_tag": "v2+aaa",
    "error": None,
    "text": "# v2: notes\nproperty: stability\n",
    "prompt_set": PROMPT_SET,
}


class PromptsPageTest(SimpleTestCase):
    def backend(self, overrides=None):
        routes = {
            ("GET", "/prompt-sets"): (
                200,
                {
                    "prompt_sets": [
                        {
                            "property": "stability",
                            "revision": "rev1",
                            "version": 2,
                            "version_tag": "v2+aaa",
                            "examples": 1,
                            "retrieval_queries": 1,
                            "error": None,
                        },
                        {"property": "overpotential", "error": "version: must be >= 1"},
                    ]
                },
            ),
            ("GET", "/prompt-sets/stability"): (200, PROMPT_FILE),
            ("PUT", "/prompt-sets/stability"): (
                200,
                PROMPT_FILE | {"version_tag": "v2+bbb", "previous_version_tag": "v2+aaa"},
            ),
        }
        routes.update(overrides or {})
        self.calls = []
        target = patch.object(analysis_views.httpx, "Client", FakeBackend(routes, self.calls))
        target.start()
        self.addCleanup(target.stop)

    def test_list(self):
        self.backend()
        response = self.client.get(reverse("prompts"))
        self.assertContains(response, "v2+aaa")
        self.assertContains(response, "Stability")
        self.assertContains(response, "version: must be &gt;= 1")
        self.assertContains(response, reverse("prompt_set", args=["stability"]))

    def test_view_shows_fields(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "Report how long the catalyst")
        self.assertContains(response, "ran for 100 h")
        self.assertContains(response, "stability test hours")
        self.assertContains(response, "constructed")
        self.assertNotContains(response, "<textarea")

    def test_edit_shows_whole_file(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["stability"]) + "?edit=1")
        self.assertContains(response, "<textarea")
        self.assertContains(response, "# v2: notes")
        self.assertContains(response, 'name="base_revision" value="rev1"')

    def test_invalid_file_opens_in_editor(self):
        broken = PROMPT_FILE | {"prompt_set": None, "version_tag": None, "error": "bad yaml"}
        self.backend({("GET", "/prompt-sets/stability"): (200, broken)})
        response = self.client.get(reverse("prompt_set", args=["stability"]))
        self.assertContains(response, "bad yaml")
        self.assertContains(response, "<textarea")

    def test_save_sends_text_and_revision(self):
        self.backend()
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "new text", "base_revision": "rev1"},
            follow=True,
        )
        self.assertIn(
            ("PUT", "/prompt-sets/stability", {"text": "new text", "base_revision": "rev1"}),
            self.calls,
        )
        self.assertContains(response, "v2+aaa → v2+bbb")

    def test_refused_save_keeps_text(self):
        self.backend(
            {("PUT", "/prompt-sets/stability"): (409, {"detail": "stability.yaml changed"})}
        )
        response = self.client.post(
            reverse("prompt_set", args=["stability"]),
            {"text": "my edit", "base_revision": "rev1"},
        )
        self.assertContains(response, "my edit")
        self.assertContains(response, "stability.yaml changed")
        self.assertContains(response, "reload the current file")
        self.assertContains(response, 'name="base_revision" value="rev1"')

    def test_unknown_property_is_404(self):
        self.backend()
        response = self.client.get(reverse("prompt_set", args=["colour"]))
        self.assertEqual(response.status_code, 404)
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
            response, 'data-pick="not_analysed" disabled title="The Analysis Runs could not be read"'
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


class RunsTableTest(SimpleTestCase):
    """The one runs table of the Analysis page, for every Run Scope."""

    def page(self, runs, query="", corpus=None):
        routes = {("GET", "/analysis/runs"): (200, {"runs": list(runs), "count": len(runs)})}
        if corpus is not None:
            routes[("GET", "/corpus")] = corpus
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
            "g1", "ground_truth", temperature=0.0, max_tokens=2048, top_p=0.9, reasoning_effort="high"
        )
        not_sent = scoped_run(
            "c1", "corpus", temperature=None, max_tokens=2048, top_p=None, reasoning_effort=None
        )
        old = scoped_run("g2", "ground_truth")  # stored before the values were recorded
        response = self.page([recorded, not_sent, old], query="?scope=all")
        for header in ("Temperature", "Max tokens", "Top P", "Reasoning effort"):
            self.assertContains(response, f"<th>{header}</th>", html=False)
        html = response.content.decode()
        g1 = html[html.index('data-run="g1"') : html.index('data-run="c1"')]
        c1 = html[html.index('data-run="c1"') : html.index('data-run="g2"')]
        g2 = html[html.index('data-run="g2"') :]
        self.assertIn(
            '<td class="temperature">0.0</td><td class="max-tokens">2048</td>'
            '<td class="top-p">0.9</td><td class="reasoning-effort">high</td>',
            g1,
        )
        # "Not sent" is a dash, "not recorded" a question mark.
        self.assertIn(
            '<td class="temperature">–</td><td class="max-tokens">2048</td>'
            '<td class="top-p">–</td><td class="reasoning-effort">–</td>',
            c1,
        )
        self.assertIn(
            '<td class="temperature">?</td><td class="max-tokens">?</td>'
            '<td class="top-p">?</td><td class="reasoning-effort">?</td>',
            g2,
        )

    def test_latest_is_per_temperature_and_max_tokens_too(self):
        runs = [
            scoped_run("g1", "ground_truth", "2026-12-08T10:00:00+00:00", temperature=0.0, max_tokens=2048),
            scoped_run("g2", "ground_truth", "2026-12-09T10:00:00+00:00", temperature=0.7, max_tokens=2048),
        ]
        rows = self.page(runs).context["runs_shown"]
        self.assertEqual([row["latest"] for row in rows], [True, True])

    def test_latest_is_per_top_p_and_reasoning_effort_too(self):
        runs = [
            scoped_run("g1", "ground_truth", "2026-12-08T10:00:00+00:00", max_tokens=2048),
            scoped_run("g2", "ground_truth", "2026-12-09T10:00:00+00:00", max_tokens=2048, top_p=0.9),
            scoped_run(
                "g3", "ground_truth", "2026-12-10T10:00:00+00:00", max_tokens=2048, reasoning_effort="high"
            ),
        ]
        rows = self.page(runs).context["runs_shown"]
        self.assertEqual([row["latest"] for row in rows], [True, True, True])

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
            scoped_run("g3", "ground_truth", "2026-12-07T10:00:00+00:00", model="other"),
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
        corpus = (200, {"runs": [{"id": "c1", "not_covered": ["10.1/c", "10.1/d"]}]})
        response = self.page(runs, corpus=corpus)
        self.assertContains(response, '<td class="documents">2</td>', html=True)
        self.assertContains(response, '<td class="documents">3</td>', html=True)
        self.assertContains(
            response, '<td class="not-covered" title="10.1/c, 10.1/d">2</td>', html=True
        )
        self.assertContains(response, '<td class="not-covered">-</td>', count=1, html=True)

    def test_corpus_overview_is_read_only_when_a_corpus_run_is_shown(self):
        self.page([scoped_run("g1", "ground_truth")], corpus=(200, {"runs": []}))
        self.assertNotIn("/corpus", [path for _, path, _ in self.calls])
        self.page([scoped_run("c1", "corpus")], "?scope=custom", corpus=(200, {"runs": []}))
        self.assertNotIn("/corpus", [path for _, path, _ in self.calls])

    def test_not_covered_is_unknown_when_the_corpus_overview_fails(self):
        response = self.page(
            [scoped_run("c1", "corpus")], corpus=(502, {"detail": "Neo4j down"})
        )
        self.assertContains(
            response,
            '<td class="not-covered" title="GET /corpus: backend returned 502: Neo4j down">?</td>',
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
    "temperature": 0.0, "max_tokens": 2048, "use_json_schema": True, "top_p": None, "reasoning_effort": None,
}
OCR_PARAMETERS = {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0}
REGISTRY = {
    "default_model": "local-chat",
    "default_embedding_model": "local-embed",
    "providers": {
        "local": {"base_url": "http://local:8080", "profile": "gpu"},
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
            "profile": "gpu",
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
        "local-embed": {"provider": "local", "role": "embedding", "state": "available", "listed": False},
        "cloud-chat": {"provider": "cloud", "role": "chat", "state": "not configured", "listed": None},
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
        puts = [body for method, path, body in self.calls if (method, path) == ("PUT", "/llm/registry")]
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
        self.post(action="save_defaults", default_model="cloud-chat", default_embedding_model="local-embed")
        saved = self.saved_registry()
        self.assertEqual(saved["default_model"], "cloud-chat")
        self.assertNotIn("default_ocr_model", saved)

    def test_add_provider_never_puts_the_key_in_the_registry(self):
        self.backend({("PUT", "/llm/providers/mistral/secret"): (200, REGISTRY_PAYLOAD)})
        response = self.post(
            action="add_provider", name="Mistral", base_url="https://api.mistral.ai/v1",
            api_key="sk-secret-1234", requires_key="on",
        )
        saved = self.saved_registry()
        self.assertEqual(saved["providers"]["mistral"], {"base_url": "https://api.mistral.ai/v1", "requires_key": True})
        self.assertNotIn("sk-secret-1234", json.dumps(saved))
        self.assertIn(("PUT", "/llm/providers/mistral/secret", {"api_key": "sk-secret-1234"}), self.calls)
        self.assertContains(response, "Added the Provider mistral.")

    def test_a_key_in_the_env_var_field_is_refused_before_sending(self):
        self.backend()
        response = self.post(action="add_provider", name="x", base_url="http://x", env_var="sk-123 456")
        self.assertContains(response, "must be a name like OPENAI_API_KEY")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_delete_provider_removes_its_models(self):
        self.backend()
        self.post(action="delete_provider", name="cloud")
        saved = self.saved_registry()
        self.assertNotIn("cloud", saved["providers"])
        self.assertNotIn("cloud-chat", saved["models"])

    def test_add_listed_and_typed_models_with_a_role(self):
        self.backend()
        self.post(
            action="add_models", provider="local", listed=["fresh-model"], manual="typed-one, typed-two",
            role="chat", temperature="0", max_tokens="2048", use_json_schema="on",
            top_p_not_sent="on", reasoning_effort="",
        )
        models = self.saved_registry()["models"]
        for name in ("fresh-model", "typed-one", "typed-two"):
            self.assertEqual(models[name], {"provider": "local", "role": "chat", "parameters": CHAT_PARAMETERS})

    def test_each_model_shows_the_parameters_of_its_role(self):
        self.backend()
        response = self.client.get(reverse("models"))
        self.assertContains(response, 'name="max_tokens" value="2048"')
        self.assertContains(response, 'name="max_tokens" value="16384"')
        self.assertContains(response, 'name="request_timeout" value="600.0"')
        self.assertContains(response, 'name="use_json_schema" checked')
        # local-embed's form sends no parameters: its fields are hidden and disabled
        embed_form = response.content.decode().split('name="model" value="local-embed"')[1].split("</form>")[0]
        self.assertRegex(embed_form, r'<input[^>]*name="temperature"[^>]*min="0" max="2" step="any" disabled>')
        self.assertNotIn('name="temperature" value', embed_form)

    def test_edit_a_chat_models_parameters(self):
        self.backend()
        response = self.post(
            action="save_model", model="cloud-chat", role="chat",
            temperature="0.7", max_tokens="8192", request_timeout="99",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"],
            {"provider": "cloud", "role": "chat",
             "parameters": {"temperature": 0.7, "max_tokens": 8192, "use_json_schema": False}},
        )
        self.assertContains(response, "Saved cloud-chat")

    def test_a_chat_model_saves_top_p_and_reasoning_effort(self):
        self.backend()
        self.post(
            action="save_model", model="cloud-chat", role="chat",
            temperature="0.7", max_tokens="8192", top_p="0.9", reasoning_effort="high",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {"temperature": 0.7, "max_tokens": 8192, "use_json_schema": False,
             "top_p": 0.9, "reasoning_effort": "high"},
        )

    def test_not_sent_saves_null(self):
        self.backend()
        self.post(
            action="save_model", model="cloud-chat", role="chat",
            temperature="", temperature_not_sent="on", max_tokens="8192", max_tokens_not_sent="on",
            top_p="", top_p_not_sent="on", reasoning_effort="", use_json_schema="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {"temperature": None, "max_tokens": 8192, "use_json_schema": True,
             "top_p": None, "reasoning_effort": None},
        )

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
        page = self.page_with(**{"cloud-chat": {
            "provider": "cloud", "role": "chat",
            "parameters": {**CHAT_PARAMETERS, "temperature": None, "top_p": 0.9, "reasoning_effort": "high"},
        }})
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
        self.assertRegex(ocr_form, r'<input type="checkbox" name="top_p_not_sent" checked disabled>')
        self.assertRegex(ocr_form, r'<select[^>]*name="reasoning_effort"[^>]*disabled>')
        self.assertRegex(ocr_form, r'<option value="" selected>not sent</option>')
        self.assertRegex(ocr_form, r'<input type="checkbox" name="temperature_not_sent" disabled>')
        add_form = page.split('value="add_models"')[1].split("</form>")[0]
        self.assertRegex(add_form, r'name="top_p_not_sent" checked>')
        self.assertRegex(add_form, r'<option value="" selected>not sent</option>')
        self.assertNotRegex(add_form, r'name="temperature_not_sent" checked')

    def test_the_ocr_form_has_no_not_sent_choice(self):
        self.backend()
        self.post(
            action="save_model", model="local-ocr", role="ocr", temperature="0", temperature_not_sent="on",
            max_tokens="16384", request_timeout="600", top_p="0.5", top_p_not_sent="on", reasoning_effort="high",
        )
        self.assertEqual(
            self.saved_registry()["models"]["local-ocr"]["parameters"],
            {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0},
        )

    def test_a_value_with_not_sent_ticked_is_refused_before_sending(self):
        self.backend()
        response = self.post(
            action="save_model", model="cloud-chat", role="chat", temperature="0", max_tokens="10",
            top_p="0.9", top_p_not_sent="on", reasoning_effort="",
        )
        self.assertContains(response, "top_p is both set to 0.9 and ticked as not sent")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_a_role_change_to_chat_saves_every_chat_key(self):
        self.backend()
        # what local-ocr's form sends once its role is changed to chat: the chat fields as it started
        self.post(
            action="save_model", model="local-ocr", role="chat", temperature="0", max_tokens="16384",
            request_timeout="600", top_p="", top_p_not_sent="on", reasoning_effort="",
        )
        self.assertEqual(
            self.saved_registry()["models"]["local-ocr"]["parameters"],
            {"temperature": 0.0, "max_tokens": 16384, "use_json_schema": False,
             "top_p": None, "reasoning_effort": None},
        )

    def test_changing_the_role_takes_the_parameters_of_the_new_role(self):
        self.backend()
        self.post(
            action="save_model", model="cloud-chat", role="ocr",
            temperature="0", max_tokens="16384", request_timeout="300", use_json_schema="on",
        )
        self.assertEqual(
            self.saved_registry()["models"]["cloud-chat"]["parameters"],
            {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 300.0},
        )

    def test_a_role_change_without_the_new_parameters_shows_the_backends_error(self):
        detail = "model 'cloud-chat' lacks the parameters request_timeout (declare them under its `parameters:`)"
        self.backend({("PUT", "/llm/registry"): (400, {"detail": detail})})
        response = self.post(action="save_model", model="cloud-chat", role="ocr", temperature="0", max_tokens="16384")
        saved = self.saved_registry()["models"]["cloud-chat"]
        self.assertEqual(saved["parameters"], {"temperature": 0.0, "max_tokens": 16384})
        self.assertContains(response, "Not saved")
        self.assertContains(response, "lacks the parameters request_timeout")

    def test_an_embedding_model_takes_no_parameters(self):
        self.backend()
        self.post(action="save_model", model="cloud-chat", role="embedding", temperature="0", max_tokens="5")
        self.assertEqual(self.saved_registry()["models"]["cloud-chat"], {"provider": "cloud", "role": "embedding"})

    def test_a_role_less_model_has_chat_parameters_or_none(self):
        self.backend()
        # the form's starting choices (top_p and reasoning_effort not sent) don't count as set
        self.post(
            action="save_model", model="cloud-chat", role="", temperature="", max_tokens="",
            top_p_not_sent="on", reasoning_effort="",
        )
        self.assertEqual(self.saved_registry()["models"]["cloud-chat"], {"provider": "cloud"})
        self.calls.clear()
        self.post(action="save_model", model="cloud-chat", role="", temperature="0.2", max_tokens="100", use_json_schema="on")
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
        response = self.post(action="save_model", model="local-ocr", role="ocr", temperature="0", max_tokens="10", request_timeout="0")
        self.assertContains(response, "request_timeout must be more than 0")
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))

    def test_inputs_carry_the_bounds(self):
        self.backend()
        response = self.client.get(reverse("models"))
        self.assertContains(response, 'name="temperature"')
        self.assertContains(response, 'min="0" max="2"')
        self.assertContains(response, 'name="max_tokens" min="1" step="1"')

    def test_add_models_with_the_parameters_of_their_role(self):
        self.backend()
        self.post(
            action="add_models", provider="local", manual="reader", role="ocr",
            temperature="0", max_tokens="16384", request_timeout="600",
        )
        self.assertEqual(
            self.saved_registry()["models"]["reader"],
            {"provider": "local", "role": "ocr",
             "parameters": {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600.0}},
        )

    def test_add_models_without_parameters_shows_the_backends_error(self):
        detail = "model 'reader' lacks the parameters temperature, max_tokens, request_timeout"
        self.backend({("PUT", "/llm/registry"): (400, {"detail": detail})})
        response = self.post(action="add_models", provider="local", manual="reader", role="ocr")
        self.assertEqual(self.saved_registry()["models"]["reader"], {"provider": "local", "role": "ocr"})
        self.assertContains(response, "lacks the parameters temperature")

    def test_set_and_clear_key(self):
        self.backend()
        response = self.post(action="set_key", name="cloud", api_key="k-123")
        self.assertIn(("PUT", "/llm/providers/cloud/secret", {"api_key": "k-123"}), self.calls)
        self.assertNotContains(response, "k-123")
        self.post(action="clear_key", name="cloud")
        self.assertIn(("DELETE", "/llm/providers/cloud/secret", None), self.calls)

    def test_backend_refusals_are_shown(self):
        self.backend({("PUT", "/llm/registry"): (400, {"detail": "the default chat model 'local-chat' is not a registered model"})})
        response = self.post(action="delete_model", model="local-chat")
        self.assertContains(response, "Not saved")
        self.assertContains(response, "is not a registered model")

    def test_a_stale_revision_is_explained(self):
        self.backend({("PUT", "/llm/registry"): (409, {"detail": "llm_models.yaml changed"})})
        response = self.post(action="delete_model", model="cloud-chat")
        self.assertContains(response, "shows the current registry")

    def test_test_new_probes_without_saving(self):
        self.backend({("POST", "/llm/providers/mistral/probe"): (200, {"state": "available", "detail": "", "listed_models": ["m-large"]})})
        response = self.post(action="test_new", name="mistral", base_url="https://api.mistral.ai/v1", api_key="k")
        self.assertContains(response, "m-large")
        self.assertContains(response, 'value="https://api.mistral.ai/v1"')
        self.assertFalse(any(method == "PUT" for method, _, _ in self.calls))


class MonitorModelRegistryTest(SimpleTestCase):
    transport = ServiceHealthTest.transport

    def test_monitor_shows_provider_status_and_links_to_models(self):
        def handler(request):
            if request.url.path == "/llm/status":
                return httpx.Response(200, json=LLM_STATUS)
            return httpx.Response(200, json={"status": "ok"})

        self.transport(handler)
        with patch.object(views.httpx, "Client", health.httpx.Client):
            response = self.client.get(reverse("monitor"))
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
        body = next(json for method, path, json in self.calls if (method, path) == ("POST", "/pipeline"))
        self.assertEqual(body["model"], "cloud-chat")

    def test_the_model_parameters_are_prefilled_from_the_default_chat_model(self):
        self.backend()
        response = self.client.get(reverse("analysis"))
        self.assertContains(response, "Model parameters")
        self.assertContains(response, 'name="temperature" value="0.0"')
        self.assertContains(response, 'name="max_tokens" value="2048"')
        # The default model's top_p and reasoning_effort are null: prefilled as not sent.
        self.assertContains(response, 'name="top_p" value=""')
        self.assertContains(response, 'name="top_p_not_sent" data-parameter="top_p_not_sent" checked')
        self.assertContains(response, 'name="temperature_not_sent" data-parameter="temperature_not_sent">')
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
        self.assertContains(response, 'name="temperature_not_sent" data-parameter="temperature_not_sent" checked')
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
        }
        self.assertEqual(parameters[""], expected)
        self.assertEqual(parameters["cloud-chat"], expected)
        self.assertNotIn("local-ocr", parameters)
        self.assertContains(response, 'id="chat-model-parameters"')

    def pipeline_body(self, form):
        self.backend()
        self.client.post(reverse("analysis"), {"action": "start_pipeline", **form})
        return next(json for method, path, json in self.calls if (method, path) == ("POST", "/pipeline"))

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

    # The form as the default chat model prefills it: temperature 0.0, max_tokens 2048, top_p
    # and reasoning_effort not sent.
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
    }

    def test_an_unchanged_prefill_sends_no_model_parameters(self):
        body = self.pipeline_body(self.PREFILLED_FORM)
        for key in ("temperature", "max_tokens", "top_p", "reasoning_effort"):
            self.assertNotIn(key, body)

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
