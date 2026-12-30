"""Start and stop the throwaway test stack (compose.test.yml), and run tests against it.

`make neo4j-test-up`, `make test-neo4j`, `make test-stack-up` and `make test-stack-down`
run this (and the same targets of make.ps1). Every command uses the compose project
`darc-el-test`, never the live one, so the live `darc-el-neo4j-kg` and its data are
never touched.

    uv run --no-project python scripts/test_stack.py neo4j-up   start only the test Neo4j; print the NEO4J_TEST_* settings
    uv run --no-project python scripts/test_stack.py pytest     fresh test Neo4j, the backend suite against it, then delete it
    uv run --no-project python scripts/test_stack.py up         test Neo4j + backend + UI, built from this checkout
    uv run --no-project python scripts/test_stack.py down       stop the test stack and delete its volumes

Extra arguments after `pytest` go to pytest. Standard library only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT = "darc-el-test"
COMPOSE = [
    "docker",
    "compose",
    "-p",
    PROJECT,
    "-f",
    "compose.yml",
    "-f",
    "compose.test.yml",
]

# Must match compose.test.yml.
NEO4J_SERVICE = "darc-el-neo4j-kg"
TEST_ENV = {
    "NEO4J_TEST_URI": "bolt://localhost:17687",
    "NEO4J_TEST_USER": "neo4j",
    "NEO4J_TEST_PASS": "test4neo4j",
}
BACKEND_URL = "http://localhost:18000"
UI_URL = "http://localhost:18081"
NEO4J_BROWSER_URL = "http://localhost:17474"


def compose(*args: str) -> None:
    command = [*COMPOSE, *args]
    print(">", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def neo4j_up() -> None:
    compose("up", "-d", "--build", "--wait", NEO4J_SERVICE)
    print("\nTest Neo4j is up. Point the backend's Neo4j tests at it with:")
    for name, value in TEST_ENV.items():
        print(f"  {name}={value}")
    print(f"Browser: {NEO4J_BROWSER_URL}")


def run_pytest(pytest_args: list[str]) -> int:
    # The suite wipes the database it is given, so it always gets a fresh one.
    compose("down", "-v")
    compose("up", "-d", "--build", "--wait", NEO4J_SERVICE)
    try:
        command = ["uv", "run", "pytest", "-q", *pytest_args]
        print(
            ">",
            " ".join(command),
            "  (in darc-el-backend, with NEO4J_TEST_*)",
            flush=True,
        )
        result = subprocess.run(
            command,
            cwd=REPO_ROOT / "darc-el-backend",
            env={**os.environ, **TEST_ENV},
            check=False,
        )
        return result.returncode
    finally:
        compose("down", "-v")


def stack_up() -> None:
    compose(
        "up", "-d", "--build", "--wait", NEO4J_SERVICE, "darc-el-backend", "darc-el-ui"
    )
    print(
        f"\nTest stack is up: UI {UI_URL}, backend {BACKEND_URL}, Neo4j {NEO4J_BROWSER_URL}"
    )
    print("Stop it and delete its data with: make test-stack-down")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"neo4j-up", "pytest", "up", "down"}:
        print(__doc__)
        return 2
    command, rest = argv[0], argv[1:]
    try:
        if command == "neo4j-up":
            neo4j_up()
        elif command == "pytest":
            return run_pytest(rest)
        elif command == "up":
            stack_up()
        else:
            compose("down", "-v")
    except subprocess.CalledProcessError as error:
        return error.returncode or 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
