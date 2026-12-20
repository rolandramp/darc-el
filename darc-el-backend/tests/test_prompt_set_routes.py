"""The Prompt Set routes, on the in-memory repository in place of Neo4j."""

import os
import unittest
from unittest.mock import patch

import yaml
from analysis.routes import prompt_set_repository
from fastapi.testclient import TestClient
from infra.errors import ServiceUnavailable
from vocabulary import Property

import main
from tests.fakes import InMemoryPromptSetRepository
from tests.paths import REPO_ROOT
from tests.test_prompt_set_service import prompt_set_data

LLM_CONFIG_PATH = REPO_ROOT / "config" / "llm_models.yaml"
TAG = r"^v\d+\+[0-9a-f]{12}$"


def text(**overrides) -> str:
    return yaml.safe_dump(prompt_set_data(**overrides), allow_unicode=True)


def stability(instructions: str = "Report stability.") -> str:
    return text(property="stability", examples=[], instructions=instructions)


class PromptSetRouteTest(unittest.TestCase):
    def setUp(self):
        self.repository = InMemoryPromptSetRepository()
        main.app.dependency_overrides[prompt_set_repository] = lambda: self.repository
        self.addCleanup(main.app.dependency_overrides.pop, prompt_set_repository, None)
        self.http = TestClient(main.app)

    def versions_of_stability(self, count: int) -> None:
        for number in range(1, count + 1):
            self.repository.save(
                Property.STABILITY, stability(f"Version {number}."), note=f"n{number}"
            )

    def test_the_list_gives_the_latest_of_every_property_and_an_error_where_there_is_none(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, text())

        response = self.http.get("/prompt-sets")

        self.assertEqual(response.status_code, 200, response.text)
        rows = {row["property"]: row for row in response.json()["prompt_sets"]}
        self.assertEqual(list(rows), [p.value for p in Property])
        row = rows["stability"]
        self.assertEqual(row["number"], 2)
        self.assertRegex(row["tag"], r"^v2\+[0-9a-f]{12}$")
        self.assertEqual(row["note"], "n2")
        self.assertTrue(row["created_at"])
        self.assertEqual((row["examples"], row["retrieval_queries"]), (0, 1))
        self.assertIsNone(row["error"])
        self.assertEqual(rows["overpotential"]["examples"], 1)
        self.assertIsNotNone(rows["economic_viability"]["error"])
        self.assertIsNone(rows["economic_viability"]["number"])

    def test_reading_a_prompt_set_gives_the_latest_version_in_full(self):
        self.versions_of_stability(2)

        response = self.http.get("/prompt-sets/stability")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["number"], 2)
        self.assertEqual(body["text"], stability("Version 2."))
        self.assertEqual(body["prompt_set"]["instructions"], "Version 2.")
        self.assertRegex(body["tag"], TAG)
        self.assertEqual(body["note"], "n2")

    def test_a_property_without_a_prompt_set_is_404(self):
        self.assertEqual(self.http.get("/prompt-sets/stability").status_code, 404)

    def test_an_unknown_property_is_422(self):
        self.assertEqual(self.http.get("/prompt-sets/colour").status_code, 422)

    def test_the_history_lists_every_version_newest_first_without_the_text(self):
        self.versions_of_stability(3)

        response = self.http.get("/prompt-sets/stability/versions")

        self.assertEqual(response.status_code, 200, response.text)
        versions = response.json()["versions"]
        self.assertEqual([v["number"] for v in versions], [3, 2, 1])
        self.assertEqual([v["note"] for v in versions], ["n3", "n2", "n1"])
        self.assertEqual(
            set(versions[0]), {"property", "number", "tag", "fingerprint", "created_at", "note"}
        )

    def test_the_history_of_a_property_without_a_prompt_set_is_empty(self):
        response = self.http.get("/prompt-sets/stability/versions")
        self.assertEqual(response.json(), {"property": "stability", "versions": []})

    def test_one_version_is_read_in_full_by_its_number(self):
        self.versions_of_stability(3)

        response = self.http.get("/prompt-sets/stability/versions/2")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["number"], 2)
        self.assertEqual(body["text"], stability("Version 2."))
        self.assertEqual(body["prompt_set"]["instructions"], "Version 2.")

    def test_a_missing_version_is_404(self):
        self.versions_of_stability(1)
        self.assertEqual(self.http.get("/prompt-sets/stability/versions/7").status_code, 404)

    def save(self, **body):
        return self.http.put("/prompt-sets/stability", json=body)

    def test_a_save_creates_the_next_version_with_its_note(self):
        self.versions_of_stability(2)
        previous_tag = self.http.get("/prompt-sets/stability").json()["tag"]

        response = self.save(text=stability("Edited."), base_version=2, note="sharper wording")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["created"])
        self.assertEqual(body["previous_tag"], previous_tag)
        self.assertEqual(body["number"], 3)
        self.assertRegex(body["tag"], r"^v3\+[0-9a-f]{12}$")
        self.assertEqual(body["note"], "sharper wording")
        self.assertEqual(body["text"], stability("Edited."))
        self.assertEqual(body["prompt_set"]["instructions"], "Edited.")
        self.assertEqual(self.repository.latest(Property.STABILITY).number, 3)

    def test_the_first_save_of_a_property_is_based_on_version_zero(self):
        response = self.save(text=stability(), base_version=0)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["number"], 1)
        self.assertIsNone(response.json()["previous_tag"])

    def test_saving_the_latest_text_again_creates_nothing(self):
        self.versions_of_stability(2)

        response = self.save(text=stability("Version 2."), base_version=2, note="ignored")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertFalse(body["created"])
        self.assertEqual((body["number"], body["note"]), (2, "n2"))
        self.assertEqual(body["previous_tag"], body["tag"])
        self.assertEqual(len(self.repository.history(Property.STABILITY)), 2)

    def test_an_invalid_prompt_set_is_400_and_writes_nothing(self):
        self.versions_of_stability(1)
        for invalid in ("property: [", "property: stability\n", text(examples=[])):
            with self.subTest(text=invalid):
                self.assertEqual(self.save(text=invalid, base_version=1).status_code, 400)
        self.assertEqual(len(self.repository.history(Property.STABILITY)), 1)

    def test_a_save_based_on_an_older_version_is_409_and_writes_nothing(self):
        self.versions_of_stability(2)

        response = self.save(text=stability("Edited."), base_version=1)

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.repository.latest(Property.STABILITY).number, 2)

    def test_the_old_base_revision_field_is_refused_with_422(self):
        self.versions_of_stability(1)

        response = self.save(text=stability("Edited."), base_revision="0123456789ab")

        self.assertEqual(response.status_code, 422, response.text)
        stale_ui = self.save(text=stability("Edited."), base_version=1, base_revision="x")
        self.assertEqual(stale_ui.status_code, 422, stale_ui.text)
        self.assertEqual(self.repository.latest(Property.STABILITY).number, 1)

    def restore(self, number: int, **body):
        return self.http.post(f"/prompt-sets/stability/versions/{number}/restore", json=body)

    def test_restoring_v2_when_v5_is_latest_creates_v6_with_the_text_of_v2(self):
        self.versions_of_stability(5)

        response = self.restore(2, note="back to the short wording")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["created"])
        self.assertEqual(body["number"], 6)
        self.assertEqual(body["text"], stability("Version 2."))
        self.assertEqual(body["note"], "back to the short wording")
        self.assertRegex(body["previous_tag"], r"^v5\+")
        latest = self.repository.latest(Property.STABILITY)
        self.assertEqual((latest.number, latest.text), (6, stability("Version 2.")))

    def test_a_restore_without_a_note_says_which_version_it_restored(self):
        self.versions_of_stability(3)
        self.assertEqual(self.restore(1).json()["note"], "restored from version 1")

    def test_restoring_the_text_of_the_latest_creates_nothing(self):
        self.versions_of_stability(2)

        response = self.restore(2)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["created"])
        self.assertEqual(response.json()["number"], 2)
        self.assertEqual(len(self.repository.history(Property.STABILITY)), 2)

    def test_restoring_a_missing_version_is_404(self):
        self.versions_of_stability(2)
        self.assertEqual(self.restore(9).status_code, 404)

    def test_a_restore_based_on_an_older_version_is_409(self):
        self.versions_of_stability(3)

        self.assertEqual(self.restore(1, base_version=2).status_code, 409)
        self.assertEqual(self.restore(1, base_version=3).status_code, 200)
        self.assertEqual(self.repository.latest(Property.STABILITY).number, 4)


class UnreachableRepository:
    """A repository whose Neo4j cannot be reached."""

    def __getattr__(self, name):
        def call(*args, **kwargs):
            raise ServiceUnavailable("Neo4j cannot be reached")

        return call


EVERY_ENDPOINT = (
    ("GET", "/prompt-sets", None),
    ("GET", "/prompt-sets/stability", None),
    ("GET", "/prompt-sets/stability/versions", None),
    ("GET", "/prompt-sets/stability/versions/1", None),
    ("PUT", "/prompt-sets/stability", {"text": stability(), "base_version": 1}),
    ("POST", "/prompt-sets/stability/versions/1/restore", {}),
)


class Neo4jDownTest(unittest.TestCase):
    def test_every_endpoint_answers_503(self):
        main.app.dependency_overrides[prompt_set_repository] = UnreachableRepository
        self.addCleanup(main.app.dependency_overrides.pop, prompt_set_repository, None)
        http = TestClient(main.app)
        for method, path, body in EVERY_ENDPOINT:
            with self.subTest(method=method, path=path):
                response = http.request(method, path, json=body)
                self.assertEqual(response.status_code, 503, response.text)

    def test_the_server_answers_503_while_its_neo4j_is_down(self):
        main.initialize_app_state(main.app, main.load_llm_registry_config(str(LLM_CONFIG_PATH)))
        unreachable = {"NEO4J_URI": "bolt://127.0.0.1:1", "NEO4J_PASS": "secret"}
        with patch.dict(os.environ, unreachable), patch("main.load_dotenv"):
            response = TestClient(main.app).get("/prompt-sets")
        self.assertEqual(response.status_code, 503, response.text)


if __name__ == "__main__":
    unittest.main()
