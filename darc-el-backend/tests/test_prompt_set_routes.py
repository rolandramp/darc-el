"""The Prompt Set routes, on the in-memory repository in place of Neo4j."""

import io
import json
import os
import threading
import unittest
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import yaml
from analysis.history_zip import write_history_zip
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


def manifest(*versions: tuple[str, int]) -> str:
    """The manifest of a History Zip listing these (Property, number) pairs."""
    return json.dumps(
        {
            "format": 1,
            "versions": [
                {
                    "property": prop,
                    "number": number,
                    "file": f"{prop}/v{number:04d}.yaml",
                    "created_at": "2026-12-20T17:27:51+00:00",
                    "note": None,
                }
                for prop, number in versions
            ],
        }
    )


class PromptSetZipRouteTest(OnTheFakeRepository):
    def upload_zip(self, content: bytes):
        return self.http.post(
            "/prompt-sets/upload.zip",
            files={"file": ("prompt-sets.zip", content, "application/zip")},
        )

    def test_the_zip_download_holds_every_version_of_every_property(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, "# c\n" + text())

        response = self.http.get("/prompt-sets/download.zip")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertIn("attachment", response.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(
                archive.namelist(),
                [
                    "manifest.json",
                    "overpotential/v0001.yaml",
                    "stability/v0001.yaml",
                    "stability/v0002.yaml",
                ],
            )
            self.assertEqual(archive.read("stability/v0001.yaml").decode(), stability("Version 1."))
            self.assertEqual(archive.read("overpotential/v0001.yaml").decode(), "# c\n" + text())

    def test_uploading_a_download_elsewhere_adds_every_version_with_its_date_and_note(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, text())
        history = self.repository.all_versions()
        downloaded = self.http.get("/prompt-sets/download.zip").content
        self.repository.versions.clear()

        response = self.upload_zip(downloaded)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {
                "results": [
                    {"property": "overpotential", "added": [1], "skipped": 0, "latest": 1},
                    {"property": "stability", "added": [1, 2], "skipped": 0, "latest": 2},
                ]
            },
        )
        self.assertEqual(self.repository.all_versions(), history)

    def test_an_upload_skips_the_versions_already_stored(self):
        self.versions_of_stability(3)
        downloaded = self.http.get("/prompt-sets/download.zip").content
        del self.repository.versions[Property.STABILITY][2]

        first = self.upload_zip(downloaded).json()["results"]
        second = self.upload_zip(downloaded).json()["results"]

        self.assertEqual(
            first, [{"property": "stability", "added": [3], "skipped": 2, "latest": 3}]
        )
        self.assertEqual(
            second, [{"property": "stability", "added": [], "skipped": 3, "latest": 3}]
        )

    def test_an_invalid_zip_is_400_names_every_problem_and_writes_nothing(self):
        archive = zipped(
            ("manifest.json", manifest(("stability", 1), ("overpotential", 1))),
            ("stability/v0001.yaml", stability()),
            ("overpotential/v0001.yaml", text(instructions="")),
            ("README.md", "hello"),
        )

        response = self.upload_zip(archive)

        self.assertEqual(response.status_code, 400, response.text)
        errors = {e["file"]: e["error"] for e in response.json()["errors"]}
        self.assertEqual(set(errors), {"overpotential/v0001.yaml", "README.md"})
        self.assertIn("instructions", errors["overpotential/v0001.yaml"])
        self.assertEqual(self.repository.all_versions(), [])

    def test_a_file_that_is_not_a_zip_is_400(self):
        response = self.upload_zip(b"not a zip")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("not a zip", response.json()["detail"])

    def test_conflicts_and_gaps_are_409_all_listed_and_nothing_is_written(self):
        self.versions_of_stability(2)
        self.repository.save(Property.OVERPOTENTIAL, text())
        before = self.repository.all_versions()
        archive = zipped(
            ("manifest.json", manifest(("stability", 1), ("stability", 2), ("overpotential", 3))),
            ("stability/v0001.yaml", stability("Other.")),
            ("stability/v0002.yaml", stability("Another.")),
            ("overpotential/v0003.yaml", text()),
        )

        response = self.upload_zip(archive)

        self.assertEqual(response.status_code, 409, response.text)
        errors = response.json()["errors"]
        self.assertEqual(len(errors), 3, errors)
        for error, pattern in zip(
            errors,
            ("overpotential: version 2 is missing", "stability: version 1", "stability: version 2"),
            strict=True,
        ):
            self.assertIn(pattern, error["error"])
        self.assertEqual(self.repository.all_versions(), before)

    def test_a_zip_over_twenty_mebibytes_packed_or_unpacked_is_413_and_writes_nothing(self):
        packed = b"x" * (20 * 1024 * 1024 + 1)
        unpacked = zipped(*((f"x{n}.yaml", b"#" * (7 * 1024 * 1024)) for n in range(3)))
        for name, content in (("packed", packed), ("unpacked", unpacked)):
            with self.subTest(name):
                self.assertEqual(self.upload_zip(content).status_code, 413)
        self.assertEqual(self.repository.all_versions(), [])

    def test_the_server_still_answers_while_it_reads_an_uploaded_zip(self):
        reading, answered = threading.Event(), threading.Event()

        def read(content):
            reading.set()
            self.assertTrue(answered.wait(10), "the server was blocked")
            return []

        # One event loop for both requests, as in the server.
        with (
            patch("analysis.routes.read_history_zip", read),
            TestClient(main.app) as http,
            ThreadPoolExecutor() as pool,
        ):
            upload = pool.submit(
                http.post, "/prompt-sets/upload.zip", files={"file": ("p.zip", b"")}
            )
            self.assertTrue(reading.wait(10))
            health = pool.submit(http.get, "/health")
            try:
                self.assertEqual(health.result(5).status_code, 200)
            finally:
                answered.set()
            self.assertEqual(upload.result(10).status_code, 200)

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
            ("POST", "/prompt-sets/upload.zip", ("p.zip", write_history_zip([]))),
        )
        for method, path, upload in requests:
            with self.subTest(method=method, path=path):
                files = {"file": upload} if upload else None
                response = http.request(method, path, files=files)
                self.assertEqual(response.status_code, 503, response.text)

    def neo4j_failing_with(self, error: Exception) -> TestClient:
        """The routes on the Neo4j repository, over a driver whose every session fails."""
        repository = Neo4jPromptSetRepository(
            FailingConnection(error),  # ty: ignore[invalid-argument-type]  # stands in for a connection
            seed_zip=None,
        )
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
