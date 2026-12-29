import json
import os
import subprocess
import sys
import unittest

from tests.paths import BACKEND_ROOT, REPO_ROOT

# Runs in its own process: in this one, other tests have loaded the driver already.
FIRST_REQUEST = """
import json, sys
from unittest.mock import patch
from fastapi.testclient import TestClient
import main

def driver_modules():
    return {name for name in sys.modules if name.split(".")[0] == "neo4j"}

main.initialize_app_state(main.app, main.load_llm_registry_config(sys.argv[1]))
with patch("main.load_dotenv"), TestClient(main.app) as http:
    before = driver_modules()
    status = http.get(sys.argv[2]).status_code
    print(json.dumps({"status": status, "loaded": sorted(driver_modules() - before)}))
"""


class FirstRequestTests(unittest.TestCase):
    def first_request(self, path):
        """The answer to a fresh server's first request, with Neo4j out of reach, and the
        modules of the Neo4j driver that the request loaded."""
        env = {
            **os.environ,
            "PYTHONPATH": str(BACKEND_ROOT / "src"),
            "NEO4J_URI": "bolt://127.0.0.1:1",
            "NEO4J_PASS": "unused",
        }
        config = REPO_ROOT / "config" / "llm_models.yaml"
        run = subprocess.run(
            [sys.executable, "-c", FIRST_REQUEST, str(config), path],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout.splitlines()[-1])

    def test_the_first_request_does_not_load_the_neo4j_driver(self):
        """Two requests that load it at the same time can see it half loaded and fail."""
        # 503 shows that the request got as far as the driver.
        self.assertEqual(self.first_request("/prompt-sets"), {"status": 503, "loaded": []})


if __name__ == "__main__":
    unittest.main()
