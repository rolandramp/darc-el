"""How the HTTP interface answers the base errors: one table decides the status code."""

import unittest

from analysis.history_zip import HistoryZipInvalid, UploadTooLarge
from fastapi import FastAPI
from fastapi.testclient import TestClient
from infra.errors import install_error_handlers


def app_raising(error: Exception) -> TestClient:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/")
    def fail():
        raise error

    return TestClient(app)


class ErrorTableTest(unittest.TestCase):
    def test_an_upload_over_its_cap_answers_413_from_any_route(self):
        response = app_raising(UploadTooLarge("the file is over 1024 KiB")).get("/")

        self.assertEqual(response.status_code, 413, response.text)
        self.assertEqual(response.json(), {"detail": "the file is over 1024 KiB"})

    def test_a_bad_archive_answers_400_with_every_bad_entry_next_to_the_detail(self):
        error = HistoryZipInvalid({"README.md": "not a Prompt Set file name", "a.yaml": "bad"})

        response = app_raising(error).get("/")

        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(
            response.json(),
            {
                "detail": str(error),
                "errors": [
                    {"file": "README.md", "error": "not a Prompt Set file name"},
                    {"file": "a.yaml", "error": "bad"},
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
