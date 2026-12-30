"""The repo's checks: Ruff lint, Ruff format on changed files, ty, the backend, UI and scripts tests.

`make check` runs all of them, in this order, and runs every step even after one fails,
then lists the failed steps, so one red suite can't hide another (`make lint`,
`make format-check`, `make types`, `make test` run parts). make.ps1 has the same targets.

    uv run --no-project python scripts/check.py [lint] [format] [types] [test-backend] [test-ui] [test-scripts]   (default: all)
    uv run --no-project python scripts/check.py test-ui-browser   (only when named: it needs Node 22+ and Chrome)

`format` checks only the Python files changed since the merge-base with `main`
(committed or not, untracked included), so older unformatted files don't fail it.
Set CHECK_BASE to compare against another ref. `types` runs ty on every Python file of both
projects and of `scripts/`, which uses the backend's environment. Every tool runs through
`uv run` in its project, so it is the project's own ruff, ty and pytest, not ones found
elsewhere on PATH.
Standard library only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND = REPO_ROOT / "darc-el-backend"
UI = REPO_ROOT / "darc-el-ui"
LINT_PATHS = ["darc-el-backend/src", "darc-el-backend/tests", "darc-el-ui", "scripts"]
RUFF = ["uv", "run", "--project", "darc-el-backend", "ruff"]


def run(command: list[str], cwd: Path = REPO_ROOT, shown: str | None = None) -> int:
    print(">", shown or " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, check=False).returncode


def git_lines(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if line]


def changed_python_files() -> list[str]:
    base_ref = os.getenv("CHECK_BASE", "main")
    base = git_lines("merge-base", base_ref, "HEAD")[0]
    files = git_lines("diff", "--name-only", "--diff-filter=ACMR", base)
    files += git_lines("ls-files", "--others", "--exclude-standard")
    return sorted({f for f in files if f.endswith(".py") and (REPO_ROOT / f).is_file()})


def lint() -> int:
    return run([*RUFF, "check", *LINT_PATHS])


def format_check() -> int:
    files = changed_python_files()
    if not files:
        print("format: no changed Python files")
        return 0
    shown = " ".join([*RUFF, "format", "--check"]) + f" <{len(files)} changed files>"
    return run([*RUFF, "format", "--check", *files], shown=shown)


def types() -> int:
    failed = False
    for cwd, path in [(BACKEND, "."), (UI, "."), (BACKEND, "../scripts")]:
        command = ["uv", "run", "ty", "check", path]
        if run(command, cwd=cwd, shown=f"{' '.join(command)}   (in {cwd.name})"):
            failed = True
    return 1 if failed else 0


def test_backend() -> int:
    return run(["uv", "run", "pytest", "-q"], cwd=BACKEND)


def test_ui() -> int:
    return run(["uv", "run", "python", "manage.py", "test", "webapp"], cwd=UI)


def test_scripts() -> int:
    return run(
        ["uv", "run", "--project", "darc-el-backend", "pytest", "-q", "scripts/tests"]
    )


def test_ui_browser() -> int:
    # Not `node --test`: it runs the file in a child process that Ctrl+C cuts off before it cleans up.
    files = sorted((UI / "browser_tests").glob("*.test.mjs"))
    failed = [
        file for file in files if run(["node", file.relative_to(REPO_ROOT).as_posix()])
    ]
    return 1 if failed else 0


STEPS = {
    "lint": lint,
    "format": format_check,
    "types": types,
    "test-backend": test_backend,
    "test-ui": test_ui,
    "test-scripts": test_scripts,
}
# Run only when named, since not every machine has Node and Chrome.
OPTIONAL_STEPS = {"test-ui-browser": test_ui_browser}


def main(argv: list[str]) -> int:
    steps = {**STEPS, **OPTIONAL_STEPS}
    unknown = [name for name in argv if name not in steps]
    if unknown:
        print(f"unknown step(s): {', '.join(unknown)}\n\n{__doc__}")
        return 2
    failed = [name for name in argv or list(STEPS) if steps[name]()]
    if failed:
        print(f"\ncheck failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
