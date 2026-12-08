import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from tests.paths import REPO_ROOT


class PromptSetRouteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for path in (REPO_ROOT / "config" / "prompts").glob("*.yaml"):
            shutil.copy(path, self.dir)
        env = patch.dict(os.environ, {"PROMPTS_DIR": str(self.dir)})
        env.start()
        self.addCleanup(env.stop)
        self.http = TestClient(main.app)

    def test_list(self):
        response = self.http.get("/prompt-sets")
        self.assertEqual(response.status_code, 200, response.text)
        rows = {row["property"]: row for row in response.json()["prompt_sets"]}
        self.assertEqual(
            set(rows), {"overpotential", "activation_energy", "stability", "economic_viability"}
        )
        self.assertIsNone(rows["overpotential"]["error"])
        self.assertRegex(rows["overpotential"]["version_tag"], r"^v\d+\+[0-9a-f]{12}$")

    def test_read_and_save(self):
        current = self.http.get("/prompt-sets/stability").json()
        self.assertEqual(current["prompt_set"]["property"], "stability")
        text = current["text"] + "# a comment\n"
        saved = self.http.put(
            "/prompt-sets/stability",
            json={"text": text, "base_revision": current["revision"]},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        body = saved.json()
        self.assertEqual(body["previous_version_tag"], current["version_tag"])
        self.assertEqual(body["version_tag"], current["version_tag"])  # comments only
        self.assertNotEqual(body["revision"], current["revision"])
        self.assertEqual((self.dir / "stability.yaml").read_text(encoding="utf-8"), text)

        stale = self.http.put(
            "/prompt-sets/stability",
            json={"text": text, "base_revision": current["revision"]},
        )
        self.assertEqual(stale.status_code, 409)

    def test_invalid_text_is_400(self):
        current = self.http.get("/prompt-sets/stability").json()
        response = self.http.put(
            "/prompt-sets/stability",
            json={
                "text": "property: stability\nversion: 0\n",
                "base_revision": current["revision"],
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_unknown_property(self):
        self.assertEqual(self.http.get("/prompt-sets/colour").status_code, 422)

    def test_missing_file_is_404(self):
        (self.dir / "stability.yaml").unlink()
        self.assertEqual(self.http.get("/prompt-sets/stability").status_code, 404)


if __name__ == "__main__":
    unittest.main()
