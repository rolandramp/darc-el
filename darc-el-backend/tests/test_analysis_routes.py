import os
import time
import unittest
from unittest.mock import patch

from analysis import AnalysisRunRequest, Neo4jPromptSetRepository
from fastapi.testclient import TestClient
from infra import tracing
from infra.neo4j import Neo4jConnection
from vocabulary import Property
from workspace import MemoryStorage, Workspace

import analyze_cli
import main
from tests.fakes import BrokenStorage, FakeModels, InMemoryPromptSetRepository, cli_workspace
from tests.paths import REPO_ROOT
from tests.test_analysis_run_service import GROUND_TRUTH, RunFixture
from tests.test_tracing import without_langfuse_env

LLM_CONFIG_PATH = REPO_ROOT / "config" / "llm_models.yaml"
LINKS = {"LANGFUSE_UI_URL": "http://localhost:3000", "LANGFUSE_PROJECT_ID": "darc-el"}


class AnalysisRouteTest(RunFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(main.app, main.load_llm_registry_config(str(LLM_CONFIG_PATH)))
        main.app.state.workspace = self.workspace
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def workspace(self, storage=None):
        return Workspace(
            source_root=self.root / "data",
            extracted_root=self.root / "extracted",
            prompt_sets=self.prompt_sets,
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            models=FakeModels(self.client),
            storage=storage or MemoryStorage(self.store),
        )

    def wait_until_done(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.http.get("/analysis/status").json()
            if status["state"] != "running":
                return status
            time.sleep(0.02)
        raise AssertionError(f"run never finished: {status}")

    def test_run_lifecycle(self):
        with self.http:
            response = self.http.post(
                "/analysis/runs", json={"properties": ["overpotential"], "temperature": 0.3}
            )
            self.assertEqual(response.status_code, 200, response.text)
            run_id = response.json()["run"]["id"]
            status = self.wait_until_done()
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["run_id"], run_id)
        self.assertEqual(status["summary"]["analysed"], 2)

        runs = self.http.get("/analysis/runs").json()
        self.assertEqual(runs["count"], 1)
        self.assertNotIn("outcomes", runs["runs"][0])
        listed = runs["runs"][0]
        self.assertEqual((listed["temperature"], listed["max_tokens"]), (0.3, 2048))

        run = self.http.get(f"/analysis/runs/{run_id}").json()
        self.assertEqual(len(run["outcomes"]), 2)

        findings = self.http.get(f"/analysis/runs/{run_id}/findings").json()
        self.assertEqual(findings["count"], 2)
        self.assertEqual(findings["findings"][0]["temperature"], 0.3)

        csv = self.http.get(f"/analysis/runs/{run_id}/findings.csv")
        self.assertEqual(csv.status_code, 200)
        self.assertTrue(csv.headers["content-type"].startswith("text/csv"))
        self.assertIn(f"findings_{run_id}.csv", csv.headers["content-disposition"])
        self.assertIn("overpotential_mV", csv.text)

    def test_invalid_requests(self):
        self.assertEqual(
            self.http.post("/analysis/runs", json={"properties": ["activity"]}).status_code, 422
        )
        self.assertEqual(self.http.post("/analysis/runs", json={"temperature": 3}).status_code, 422)
        self.assertEqual(self.http.get("/analysis/runs/nope").status_code, 404)
        self.assertEqual(self.http.get("/analysis/runs/nope/findings.csv").status_code, 404)
        self.assertEqual(self.http.post("/analysis/runs/cancel").status_code, 409)

    def test_retrieval_without_embedding_model_is_502(self):
        response = self.http.post("/analysis/runs", json={"method": "retrieval"})
        self.assertEqual(response.status_code, 502, response.text)

    def test_store_value_error_is_502(self):
        class Store:
            def list_runs(self):
                raise ValueError("bad node")

        main.app.state.workspace = lambda: self.workspace(MemoryStorage(Store()))
        response = self.http.get("/analysis/runs")
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["detail"], "Analysis store failed: bad node")

    def test_a_property_without_a_prompt_set_is_404(self):
        self.prompt_sets = InMemoryPromptSetRepository()
        response = self.http.post("/analysis/runs", json={"properties": ["overpotential"]})
        self.assertEqual(response.status_code, 404, response.text)
        self.assertFalse(main.app.state.operations.busy())

    def test_neo4j_down_is_503_and_starts_nothing(self):
        self.prompt_sets = Neo4jPromptSetRepository(
            Neo4jConnection(uri="bolt://127.0.0.1:1", password="unused")
        )
        self.addCleanup(self.prompt_sets.close)
        response = self.http.post("/analysis/runs", json={"properties": ["overpotential"]})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertFalse(main.app.state.operations.busy())
        self.assertEqual(self.store.list_runs(), [])
        trial = self.http.post(
            "/analysis/trial", json={"doi": "10.1039/D3MH02090H", "property": "overpotential"}
        )
        self.assertEqual(trial.status_code, 503, trial.text)

    def test_second_start_while_running_is_409(self):
        main.app.state.operations.status("analysis")["state"] = "running"
        self.assertEqual(self.http.post("/analysis/runs", json={}).status_code, 409)

    def test_delete_run(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        response = self.http.delete(f"/analysis/runs/{run.id}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"run_id": run.id, "findings_removed": 2})
        self.assertEqual(self.http.get(f"/analysis/runs/{run.id}").status_code, 404)
        self.assertEqual(self.http.delete(f"/analysis/runs/{run.id}").status_code, 404)

    def test_delete_run_is_refused_while_a_background_operation_runs(self):
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        main.app.state.operations.status("extraction")["state"] = "running"
        self.assertEqual(self.http.delete(f"/analysis/runs/{run.id}").status_code, 409)
        self.assertIsNotNone(self.store.get_run(run.id))

    def links_on(self):
        for env in (without_langfuse_env(), patch.dict(os.environ, LINKS)):
            env.start()
            self.addCleanup(env.stop)

    def test_a_traced_run_links_to_its_langfuse_session(self):
        self.links_on()
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        session = f"http://localhost:3000/project/darc-el/sessions/{run.id}"
        for traced, expected in ((True, session), (False, None), (None, None)):
            with self.subTest(traced=traced):
                self.store.save_run(run.model_copy(update={"traced": traced}))
                listed = self.http.get("/analysis/runs").json()["runs"][0]
                detail = self.http.get(f"/analysis/runs/{run.id}").json()
                self.assertEqual(listed["langfuse_session_url"], expected)
                self.assertEqual(detail["langfuse_session_url"], expected)

    def test_a_traced_run_has_no_link_without_the_link_variables(self):
        with without_langfuse_env():
            run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
            self.store.save_run(run.model_copy(update={"traced": True}))
            detail = self.http.get(f"/analysis/runs/{run.id}").json()
        self.assertIsNone(detail["langfuse_session_url"])

    def test_the_status_of_a_started_traced_run_has_its_link(self):
        self.links_on()
        with (
            patch.object(tracing, "tracing_active_now", return_value=True),
            self.http,
        ):
            response = self.http.post("/analysis/runs", json={"properties": ["overpotential"]})
            started = response.json()["run"]
            status = self.http.get("/analysis/status").json()
            self.wait_until_done()
        session = f"http://localhost:3000/project/darc-el/sessions/{started['id']}"
        self.assertEqual(started["langfuse_session_url"], session)
        self.assertEqual(status["langfuse_session_url"], session)

    def test_store_failure_is_502(self):
        main.app.state.workspace = lambda: self.workspace(BrokenStorage())
        self.assertEqual(self.http.get("/analysis/runs").status_code, 502)


class AnalyzeCliRunTest(RunFixture):
    def test_run_without_store_writes_csv_and_report(self):
        out = self.root / "runs"
        with (
            cli_workspace(
                models=FakeModels(self.client, default_model="cli-model"),
                ground_truth=GROUND_TRUTH,
                prompt_sets=self.prompt_sets,
            ),
            patch("builtins.print"),
        ):
            code = analyze_cli.main(
                [
                    "run",
                    "--no-store",
                    "--properties",
                    "overpotential,stability",
                    "--extracted-root",
                    str(self.root / "extracted"),
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(code, 0)
        csv_files = list(out.glob("*.csv"))
        self.assertEqual(len(csv_files), 1)
        self.assertTrue((out / (csv_files[0].stem + ".json")).exists())
        self.assertIn("cli-model", csv_files[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
