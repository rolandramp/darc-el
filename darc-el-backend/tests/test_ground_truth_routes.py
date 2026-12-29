"""The /ground-truth routes, and that everything else on the server uses what they import."""

import asyncio
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
from ground_truth import InMemoryGroundTruthStore, Neo4jGroundTruthStore
from infra.neo4j import Neo4jConnection
from workspace import MemoryStorage

import main
from tests.paths import REPO_ROOT
from tests.test_pipeline import NO_PDF, A, B, PipelineFixture, workspace

DAYS = [f"2026-01-0{day}T08:00:00+00:00" for day in range(1, 10)]
HEADER = "doi,material,overpotential (mV),stability test (h)"


class RoutesFixture(PipelineFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        self.truth = InMemoryGroundTruthStore(now=iter(DAYS).__next__)
        main.app.state.workspace = self.workspace
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)
        self.http.__enter__()  # one event loop, so that Background Operations go on
        self.addCleanup(self.http.__exit__, None, None, None)

    def workspace(self):
        """Like the server's: a new one per request, on the same stores."""
        storage = MemoryStorage(self.store, self.chunks, ground_truth=lambda: self.truth)
        return workspace(self, "stored").replace(storage=storage)

    def import_file(self, *rows, name="first.csv", header=HEADER, **form):
        data = "\n".join([header, *rows]).encode()
        return self.http.post("/ground-truth/import", files={"file": (name, data)}, data=form)

    def documents(self):
        """What GET /ground-truth lists, by DOI."""
        response = self.http.get("/ground-truth")
        self.assertEqual(response.status_code, 200, response.text)
        return {document["doi"]: document for document in response.json()["documents"]}

    def pipeline(self, **request):
        """The answer to POST /pipeline and the status once it has ended."""
        response = self.http.post(
            "/pipeline", json={"properties": ["overpotential"], "methods": ["prompted"], **request}
        )
        self.assertEqual(response.status_code, 202, response.text)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = self.http.get("/pipeline/status").json()
            if status["state"] != "running":
                self.assertEqual(status["state"], "completed", status)
                return response.json(), status
            time.sleep(0.02)
        self.fail("the pipeline did not finish")


class GroundTruthRoutesTest(RoutesFixture):
    def test_what_was_imported_is_listed_with_its_origin(self):
        response = self.import_file(
            f"{A},S-FeCo,310,not assessed", ",Pt,320,not assessed", f"{B},Ni,1,2"
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["added"], [A, B])

        body = self.http.get("/ground-truth").json()

        self.assertEqual((body["document_count"], body["material_count"]), (2, 3))
        self.assertEqual(
            body["documents"][1],
            {
                "doi": A,
                "material_count": 2,
                "covered_properties": ["overpotential"],
                "source_file": "first.csv",
                "imported_at": DAYS[0],
            },
        )
        self.assertEqual(
            sorted(body["documents"][0]["covered_properties"]), ["overpotential", "stability"]
        )

    def test_one_document_is_read_with_its_rows_in_stored_order(self):
        header = f"{HEADER},economic viability"
        skip = "not assessed"
        rows = (f"{A},S-FeCo,~300,{skip},cheap", f",Pt,320,{skip},", f",Ag,310,{skip},")
        imported = self.import_file(*rows, f"{B},Ni,1,2,", header=header)
        self.assertEqual(imported.status_code, 200, imported.text)

        response = self.http.get(f"/ground-truth/doi:{A.upper()}")

        self.assertEqual(response.status_code, 200, response.text)
        blank = {"values": {}, "unparsed": {}, "economic_viability": None}
        self.assertEqual(
            response.json(),
            {
                "doi": A,
                "material_count": 3,
                "covered_properties": ["economic_viability", "overpotential"],
                "source_file": "first.csv",
                "imported_at": DAYS[0],
                "materials": [
                    {
                        **blank,
                        "material": "S-FeCo",
                        "unparsed": {"overpotential_mV": "~300"},
                        "economic_viability": "cheap",
                    },
                    {**blank, "material": "Pt", "values": {"overpotential_mV": 320.0}},
                    {**blank, "material": "Ag", "values": {"overpotential_mV": 310.0}},
                ],
            },
        )

    def test_a_document_without_ground_truth_is_404(self):
        self.import_file(f"{A},S-FeCo,310,")
        http = TestClient(main.app, raise_server_exceptions=False)
        response = http.get(f"/ground-truth/{B}")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn(B, response.json()["detail"])

    def test_nothing_stored_is_an_empty_list(self):
        self.assertEqual(
            self.http.get("/ground-truth").json(),
            {"document_count": 0, "material_count": 0, "documents": []},
        )

    def test_a_conflicting_document_stays_and_is_named_while_the_others_are_imported(self):
        self.import_file(f"{A},S-FeCo,310,", f"{B},Ni,195,", name="first.csv")

        rows = [f"{A},S-FeCo,999,", f"{B},Ni,195,", f"{NO_PDF},New,1,"]
        response = self.import_file(",Above,1,", *rows, name="second.csv")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {
                "added": [NO_PDF],
                "skipped": [B],
                "replaced": [],
                "conflicts": [{"doi": A, "source_file": "first.csv", "imported_at": DAYS[0]}],
                "orphan_rows": [2],
                "unparsed_cell_count": 0,
            },
        )
        self.assertEqual(self.documents()[A]["source_file"], "first.csv")

    def test_replace_overwrites_a_conflicting_document(self):
        self.import_file(f"{A},S-FeCo,310,", name="first.csv")

        response = self.import_file(f"{A},S-FeCo,999,", name="second.csv", replace="true")

        self.assertEqual((response.json()["replaced"], response.json()["conflicts"]), ([A], []))
        self.assertEqual(self.documents()[A]["source_file"], "second.csv")

    def test_a_file_that_cannot_be_read_is_400_with_the_reason_and_changes_nothing(self):
        self.import_file(f"{A},S-FeCo,310,")
        before = self.documents()
        for name, header, reason in (
            ("truth.csv", "Title,Material", "missing column 'doi'"),
            ("truth.xlsx", HEADER, "not an .xlsx workbook"),
            ("truth.pdf", HEADER, "must be .xlsx or .csv"),
        ):
            with self.subTest(name):
                response = self.import_file(
                    f"{A},S-FeCo,999,", name=name, header=header, replace="true"
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn(reason, response.json()["detail"])
        with patch("ground_truth.file_reader.MAX_UPLOAD_BYTES", 10):
            self.assertEqual(self.import_file(f"{A},S-FeCo,999,").status_code, 400)
        self.assertEqual(self.documents(), before)

    def test_delete_one_document_and_then_all(self):
        self.import_file(f"{A},S-FeCo,310,", f"{B},Ni,195,", f"{NO_PDF},X,1,")

        response = self.http.delete(f"/ground-truth/doi:{NO_PDF.upper()}")
        self.assertEqual((response.status_code, response.json()), (200, {"doi": NO_PDF}))
        self.assertEqual(sorted(self.documents()), sorted([A, B]))
        self.assertEqual(self.http.delete(f"/ground-truth/{NO_PDF}").status_code, 404)

        response = self.http.delete("/ground-truth")
        self.assertEqual((response.status_code, response.json()), (200, {"removed": 2}))
        self.assertEqual(self.documents(), {})
        self.assertEqual(self.http.delete("/ground-truth").status_code, 404)

    def test_reading_what_is_no_doi_is_400(self):
        self.import_file(f"{A},S-FeCo,310,")
        for path in ("/ground-truth/", "/ground-truth/nonsense"):
            with self.subTest(path):
                self.assertEqual(self.http.get(path).status_code, 400)

    def test_deleting_what_is_no_doi_deletes_nothing(self):
        self.import_file(f"{A},S-FeCo,310,")
        for path in ("/ground-truth/", "/ground-truth/nonsense"):
            with self.subTest(path):
                self.assertEqual(self.http.delete(path).status_code, 400)
        self.assertEqual(list(self.documents()), [A])

    def test_the_workbook_routes_are_gone(self):
        self.assertEqual(self.http.put("/ground-truth").status_code, 405)
        self.assertEqual(self.http.post("/ground-truth/restore").status_code, 405)


class DownloadTest(RoutesFixture):
    def download(self, format):
        return self.http.get("/ground-truth/file", params={"format": format})

    def test_a_download_imports_into_an_empty_store_and_is_skipped_by_the_same_one(self):
        self.import_file(f"{A},S-FeCo,~300,not assessed", f'{B},"=Ni, ""x""",1.5,2', f"{B},,,")
        stored = [(d.doi, d.ground_truth) for d in self.truth.read_all()]
        full = self.truth
        for format, media_type in (
            ("csv", "text/csv; charset=utf-8"),
            ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ):
            with self.subTest(format):
                self.truth = full
                response = self.download(format)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["content-type"], media_type)
                self.assertEqual(
                    response.headers["content-disposition"],
                    f'attachment; filename="ground_truth.{format}"',
                )
                files = {"file": (f"ground_truth.{format}", response.content)}
                again = self.http.post("/ground-truth/import", files=files).json()
                self.assertEqual(sorted(again["skipped"]), sorted([A, B]))
                self.truth = InMemoryGroundTruthStore()
                self.http.post("/ground-truth/import", files=files)
                self.assertEqual([(d.doi, d.ground_truth) for d in self.truth.read_all()], stored)

    def test_two_csv_downloads_are_identical(self):
        self.import_file(f"{B},Ni,1,2", f"{A},S-FeCo,310,")
        first, second = self.download("csv"), self.download("csv")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.content, second.content)

    def test_without_ground_truth_it_is_404(self):
        for format in ("csv", "xlsx"):
            response = self.download(format)
            self.assertEqual(response.status_code, 404)
            self.assertIn("no Ground Truth", response.json()["detail"])

    def test_an_unknown_format_is_refused(self):
        self.import_file(f"{A},S-FeCo,310,")
        for format in ("json", ""):
            response = self.download(format)
            self.assertEqual(response.status_code, 400)
            self.assertIn("csv or xlsx", response.json()["detail"])


class ConsumersTest(RoutesFixture):
    def test_documents_runs_trials_and_benchmarks_use_what_was_imported(self):
        self.import_file(f"{A},S-FeCo,310,")

        listed = self.http.get("/documents").json()["documents"]
        self.assertEqual({d["doi"]: d["in_ground_truth"] for d in listed}, {A: True, B: False})

        reply, status = self.pipeline()
        self.assertEqual((reply["dois"], status["scope"]), ([A], "ground_truth"))
        self.assertEqual(status["benchmark"]["ground_truth"], "Neo4j")

        request = {"method": "prompted", "properties": ["overpotential"], "scope": "ground_truth"}
        run = self.http.post("/analysis/runs", json=request).json()["run"]
        self.assertEqual(run["dois"], [A])

        trial = self.http.post("/analysis/trial", json={"doi": A, "property": "overpotential"})
        self.assertEqual(trial.json()["expected"]["values"], {"overpotential_mV": [310.0]})

        report = self.http.post("/benchmark", json={"run_ids": status["run_ids"]}).json()
        self.assertEqual([row["value_recall"] for row in report["rows"]], [1.0])

    def test_with_nothing_stored_the_benchmark_is_404_and_the_pipeline_skips_it(self):
        reply, status = self.pipeline()
        self.assertEqual((sorted(reply["dois"]), status["scope"]), (sorted([A, B]), "corpus"))
        stages = {stage["name"]: stage["state"] for stage in status["stages"]}
        self.assertEqual(stages["benchmark"], "skipped")

        response = self.http.post("/benchmark", json={})
        self.assertEqual(response.status_code, 404)
        self.assertIn("There is no Ground Truth", response.json()["detail"])

    def test_with_neo4j_out_of_reach_nothing_starts_and_the_documents_are_listed(self):
        self.pipeline()  # so that the Renditions a run needs are there
        runs = len(self.store.list_runs())
        connection = Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        self.truth = Neo4jGroundTruthStore(connection)

        for path, kind in (("/pipeline", "pipeline"), ("/analysis/runs", "analysis")):
            with self.subTest(path):
                before = self.http.get(f"/{kind}/status").json()
                response = self.http.post(path, json={})
                self.assertEqual(response.status_code, 503, response.text)
                self.assertIn("Neo4j cannot be reached", response.json()["detail"])
                self.assertEqual(self.http.get(f"/{kind}/status").json(), before)
        self.assertEqual(len(self.store.list_runs()), runs)
        for answer in (
            self.http.get("/ground-truth"),
            self.http.get(f"/ground-truth/{A}"),
            self.import_file(f"{A},S-FeCo,310,"),
            self.http.post("/benchmark", json={}),
        ):
            self.assertEqual(answer.status_code, 503, answer.text)
        self.assertEqual(self.http.get("/documents").json()["count"], 2)

    def test_the_ground_truth_is_never_read_on_the_event_loop(self):
        """A Neo4j that answers slowly would otherwise hold up every other request."""
        on_loop = []
        read_all = self.truth.read_all

        def read():
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return read_all()

        self.truth.read_all = read
        self.http.post("/analysis/trial", json={"doi": A, "property": "overpotential"})
        self.assertEqual(on_loop, [False])
