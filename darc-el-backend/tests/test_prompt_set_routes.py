"""The Prompt Set routes, on the in-memory repository in place of Neo4j."""

import io
import os
import unittest
import warnings
import zipfile
from unittest.mock import patch

import yaml
from analysis.prompt_store import Neo4jPromptSetRepository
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


class OnTheFakeRepository(unittest.TestCase):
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


class PromptSetRouteTest(OnTheFakeRepository):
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


class PromptSetFileRouteTest(OnTheFakeRepository):
    """Download and upload: one `<property>.yaml`, or all of them as a zip."""

    def upload(self, content: bytes | str, prop: str = "stability", **form):
        if isinstance(content, str):
            content = content.encode("utf-8")
        return self.http.post(
            f"/prompt-sets/{prop}/upload",
            files={"file": (f"{prop}.yaml", content, "application/yaml")},
            data=form,
        )

    def test_a_download_is_the_stored_text_as_an_attached_yaml_file(self):
        self.repository.save(Property.STABILITY, "# keep this comment\n" + stability())

        response = self.http.get("/prompt-sets/stability/download")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.content, ("# keep this comment\n" + stability()).encode())
        self.assertIn("yaml", response.headers["content-type"])
        self.assertEqual(
            response.headers["content-disposition"], 'attachment; filename="stability.yaml"'
        )

    def test_a_download_of_a_given_version_is_that_versions_exact_text(self):
        self.versions_of_stability(3)

        response = self.http.get("/prompt-sets/stability/download?version=2")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.text, stability("Version 2."))

    def test_downloading_a_missing_prompt_set_or_version_is_404(self):
        self.assertEqual(self.http.get("/prompt-sets/stability/download").status_code, 404)
        self.versions_of_stability(1)
        response = self.http.get("/prompt-sets/stability/download?version=5")
        self.assertEqual(response.status_code, 404)

    def test_an_upload_creates_the_next_version_with_its_note(self):
        self.versions_of_stability(1)

        response = self.upload(stability("Uploaded."), note="from my laptop")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["created"])
        self.assertEqual((body["number"], body["note"]), (2, "from my laptop"))
        self.assertRegex(body["previous_tag"], r"^v1\+")
        self.assertEqual(body["text"], stability("Uploaded."))

    def test_downloading_then_uploading_the_same_file_creates_nothing(self):
        self.repository.save(Property.STABILITY, "# comment\r\n" + stability())
        downloaded = self.http.get("/prompt-sets/stability/download").content

        response = self.upload(downloaded)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["created"])
        self.assertEqual(len(self.repository.history(Property.STABILITY)), 1)

    def test_an_upload_with_a_byte_order_mark_is_read_without_it(self):
        response = self.upload(b"\xef\xbb\xbf" + stability().encode("utf-8"))

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.repository.latest(Property.STABILITY).text, stability())

    def test_a_version_key_in_an_uploaded_file_is_ignored(self):
        self.versions_of_stability(2)
        with_version = "version: 9\n" + stability("Old file.")

        response = self.upload(with_version)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["number"], 3)
        self.assertRegex(response.json()["tag"], r"^v3\+")

    def test_an_upload_based_on_an_older_version_is_409(self):
        self.versions_of_stability(2)

        response = self.upload(stability("Late."), base_version="1")

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.upload(stability("On time."), base_version="2").status_code, 200)

    def test_an_upload_for_another_property_or_not_utf8_or_invalid_is_400(self):
        for content in (text(), "property: [", "Résumé".encode("latin-1")):
            with self.subTest(content=content):
                self.assertEqual(self.upload(content).status_code, 400)
        self.assertEqual(self.repository.history(Property.STABILITY), [])

    def test_an_upload_over_one_mebibyte_is_413(self):
        too_big = stability() + "#" * (1024 * 1024) + "\n"
        self.assertEqual(self.upload(too_big).status_code, 413)
        self.assertEqual(self.repository.history(Property.STABILITY), [])


def zipped(*entries: tuple[str, bytes | str], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a duplicate name, on purpose
        for name, content in entries:
            archive.writestr(name, content)
    return buffer.getvalue()


class PromptSetZipRouteTest(OnTheFakeRepository):
    def upload_zip(self, content: bytes, **form):
        return self.http.post(
            "/prompt-sets/upload.zip",
            files={"file": ("prompt-sets.zip", content, "application/zip")},
            data=form,
        )

    def history_sizes(self) -> dict[str, int]:
        return {prop.value: len(self.repository.history(prop)) for prop in Property}

    def test_the_zip_download_holds_the_latest_yaml_of_every_property_that_has_one(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, "# c\n" + text())

        response = self.http.get("/prompt-sets/download.zip")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertIn("attachment", response.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(sorted(archive.namelist()), ["overpotential.yaml", "stability.yaml"])
            self.assertEqual(archive.read("stability.yaml").decode(), stability("Version 2."))
            self.assertEqual(archive.read("overpotential.yaml").decode(), "# c\n" + text())

    def test_uploading_the_downloaded_zip_again_changes_nothing(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, text())
        before = self.history_sizes()
        downloaded = self.http.get("/prompt-sets/download.zip").content

        response = self.upload_zip(downloaded, note="round trip")

        self.assertEqual(response.status_code, 200, response.text)
        results = response.json()["results"]
        self.assertEqual(
            [(r["property"], r["number"], r["created"]) for r in results],
            [("overpotential", 1, False), ("stability", 2, False)],
        )
        self.assertEqual(self.history_sizes(), before)

    def test_a_zip_upload_saves_each_changed_file_as_the_next_version_with_the_note(self):
        self.versions_of_stability(1)
        archive = zipped(
            ("stability.yaml", "version: 4\n" + stability("Zipped.")),
            ("overpotential.yaml", "\ufeff" + text()),
        )

        response = self.upload_zip(archive, note="bulk edit")

        self.assertEqual(response.status_code, 200, response.text)
        results = {r["property"]: r for r in response.json()["results"]}
        self.assertEqual(set(results), {"stability", "overpotential"})
        self.assertEqual(
            (results["stability"]["number"], results["stability"]["created"]), (2, True)
        )
        self.assertRegex(results["stability"]["tag"], r"^v2\+[0-9a-f]{12}$")
        self.assertEqual(results["overpotential"]["number"], 1)
        latest = self.repository.latest(Property.STABILITY)
        self.assertEqual((latest.note, latest.prompt_set.instructions), ("bulk edit", "Zipped."))
        self.assertEqual(self.repository.latest(Property.OVERPOTENTIAL).text, text())

    def test_a_zip_with_one_invalid_file_writes_nothing_and_names_that_file(self):
        archive = zipped(
            ("stability.yaml", stability("Fine.")),
            ("overpotential.yaml", text(instructions="")),
        )

        response = self.upload_zip(archive)

        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual([e["file"] for e in response.json()["errors"]], ["overpotential.yaml"])
        self.assertIn("overpotential.yaml", response.json()["detail"])
        self.assertEqual(self.repository.list_latest(), [])

    def test_every_bad_entry_of_a_zip_is_listed(self):
        archive = zipped(
            ("stability.yaml", stability()),
            ("stability.yaml", stability("Again.")),
            ("prompts/overpotential.yaml", text()),
            ("README.md", "hello"),
            ("overpotential.yaml", stability()),
            ("economic_viability.yaml", "property: ["),
        )

        response = self.upload_zip(archive)

        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(
            sorted(e["file"] for e in response.json()["errors"]),
            [
                "README.md",
                "economic_viability.yaml",
                "overpotential.yaml",
                "prompts/overpotential.yaml",
                "stability.yaml",
            ],
        )
        self.assertEqual(self.repository.list_latest(), [])

    def test_not_a_zip_or_an_empty_zip_is_400(self):
        for content in (b"not a zip", zipped()):
            with self.subTest(content=content):
                self.assertEqual(self.upload_zip(content).status_code, 400)

    def test_a_zip_over_five_mebibytes_unpacked_is_413_and_writes_nothing(self):
        bomb = zipped(*((f"x{n}.yaml", b"#" * (1024 * 1024)) for n in range(6)))
        self.assertLess(len(bomb), 100_000)

        self.assertEqual(self.upload_zip(bomb).status_code, 413)
        self.assertEqual(self.repository.list_latest(), [])

    def test_an_entry_over_one_mebibyte_is_refused(self):
        big = stability() + "#" * (1024 * 1024) + "\n"
        response = self.upload_zip(zipped(("stability.yaml", big)))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["errors"][0]["file"], "stability.yaml")

    def test_the_zip_routes_are_not_taken_for_a_property(self):
        self.assertNotEqual(self.http.get("/prompt-sets/download.zip").status_code, 422)
        self.assertNotEqual(self.upload_zip(zipped()).status_code, 422)


class UnreachableRepository:
    """A repository whose Neo4j cannot be reached."""

    def __getattr__(self, name):
        def call(*args, **kwargs):
            raise ServiceUnavailable("Neo4j cannot be reached")

        return call


class FailingConnection:
    """A Neo4j connection whose driver opens sessions that fail with `error`."""

    uri = "bolt://failing:7687"

    def __init__(self, error: Exception) -> None:
        self.error = error

    def create_driver(self):
        error = self.error

        class Driver:
            def session(self):
                raise error

            def close(self):
                pass

        return Driver()

    def ensure_schema(self, session):
        pass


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

    def test_the_file_endpoints_answer_503(self):
        main.app.dependency_overrides[prompt_set_repository] = UnreachableRepository
        self.addCleanup(main.app.dependency_overrides.pop, prompt_set_repository, None)
        http = TestClient(main.app)
        requests = (
            ("GET", "/prompt-sets/stability/download", None),
            ("GET", "/prompt-sets/download.zip", None),
            ("POST", "/prompt-sets/stability/upload", ("stability.yaml", stability())),
            ("POST", "/prompt-sets/upload.zip", ("p.zip", zipped(("stability.yaml", stability())))),
        )
        for method, path, upload in requests:
            with self.subTest(method=method, path=path):
                files = {"file": upload} if upload else None
                response = http.request(method, path, files=files)
                self.assertEqual(response.status_code, 503, response.text)

    def neo4j_failing_with(self, error: Exception) -> TestClient:
        """The routes on the Neo4j repository, over a driver whose every session fails."""
        repository = Neo4jPromptSetRepository(FailingConnection(error), seed_dir=None)
        main.app.dependency_overrides[prompt_set_repository] = lambda: repository
        self.addCleanup(main.app.dependency_overrides.pop, prompt_set_repository, None)
        return TestClient(main.app)

    def test_a_neo4j_database_that_is_not_available_answers_503(self):
        from neo4j.exceptions import DatabaseUnavailable

        http = self.neo4j_failing_with(DatabaseUnavailable("database is starting"))
        for method, path, body in EVERY_ENDPOINT:
            with self.subTest(method=method, path=path):
                response = http.request(method, path, json=body)
                self.assertEqual(response.status_code, 503, response.text)

    def test_any_other_neo4j_failure_answers_502_naming_neo4j(self):
        from neo4j.exceptions import AuthError, ConfigurationError

        for error in (AuthError("wrong password"), ConfigurationError("bad settings")):
            http = self.neo4j_failing_with(error)
            for method, path, body in EVERY_ENDPOINT:
                with self.subTest(error=type(error).__name__, method=method, path=path):
                    response = http.request(method, path, json=body)
                    self.assertEqual(response.status_code, 502, response.text)
                    self.assertIn("Neo4j", response.json()["detail"])

    def test_the_server_answers_503_while_its_neo4j_is_down(self):
        main.initialize_app_state(main.app, main.load_llm_registry_config(str(LLM_CONFIG_PATH)))
        unreachable = {"NEO4J_URI": "bolt://127.0.0.1:1", "NEO4J_PASS": "secret"}
        with patch.dict(os.environ, unreachable), patch("main.load_dotenv"):
            response = TestClient(main.app).get("/prompt-sets")
        self.assertEqual(response.status_code, 503, response.text)


if __name__ == "__main__":
    unittest.main()
