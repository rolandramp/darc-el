"""Tests for scripts/langfuse_env.py, through fill_env on a real temp file."""

import importlib.util
import re
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "langfuse_env.py"
_spec = importlib.util.spec_from_file_location("langfuse_env", _SCRIPT)
assert _spec is not None and _spec.loader is not None
langfuse_env = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(langfuse_env)
fill_env = langfuse_env.fill_env


def read_env(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key] = value
    return values


def test_creates_missing_env_with_every_key(tmp_path):
    env = tmp_path / ".env"

    added = fill_env(env)

    values = read_env(env)
    assert set(added) == set(values)
    for key in (
        "LANGFUSE_POSTGRES_PASSWORD",
        "LANGFUSE_SALT",
        "LANGFUSE_ENCRYPTION_KEY",
        "LANGFUSE_NEXTAUTH_SECRET",
        "LANGFUSE_CLICKHOUSE_PASSWORD",
        "LANGFUSE_REDIS_AUTH",
        "LANGFUSE_MINIO_ROOT_PASSWORD",
        "LANGFUSE_INIT_ORG_ID",
        "LANGFUSE_INIT_ORG_NAME",
        "LANGFUSE_INIT_PROJECT_ID",
        "LANGFUSE_INIT_PROJECT_NAME",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY",
        "LANGFUSE_INIT_PROJECT_SECRET_KEY",
        "LANGFUSE_INIT_USER_EMAIL",
        "LANGFUSE_INIT_USER_NAME",
        "LANGFUSE_INIT_USER_PASSWORD",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
    ):
        assert values.get(key), key


def test_generated_values_have_the_formats_langfuse_expects(tmp_path):
    env = tmp_path / ".env"

    fill_env(env)

    values = read_env(env)
    assert re.fullmatch(r"[0-9a-f]{64}", values["LANGFUSE_ENCRYPTION_KEY"])
    uuid = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    assert re.fullmatch(rf"pk-lf-{uuid}", values["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"])
    assert re.fullmatch(rf"sk-lf-{uuid}", values["LANGFUSE_INIT_PROJECT_SECRET_KEY"])
    assert values["LANGFUSE_INIT_USER_EMAIL"] == "admin@darc-el.local"
    assert values["LANGFUSE_BASE_URL"] == "http://localhost:3000"
    # The DATABASE_URL in compose embeds the Postgres password unescaped.
    assert re.fullmatch(r"[A-Za-z0-9_-]+", values["LANGFUSE_POSTGRES_PASSWORD"])


def test_backend_keys_equal_the_init_keys(tmp_path):
    env = tmp_path / ".env"

    fill_env(env)

    values = read_env(env)
    assert values["LANGFUSE_PUBLIC_KEY"] == values["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"]
    assert values["LANGFUSE_SECRET_KEY"] == values["LANGFUSE_INIT_PROJECT_SECRET_KEY"]


def test_second_run_adds_nothing_and_changes_nothing(tmp_path):
    env = tmp_path / ".env"
    fill_env(env)
    before = env.read_bytes()

    added = fill_env(env)

    assert added == {}
    assert env.read_bytes() == before


def test_keeps_existing_values_and_other_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# Neo4j credentials\n"
        "NEO4J_PASS=secret\n"
        "LANGFUSE_SALT=my-own-salt\n"
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-mine\n",
        encoding="utf-8",
    )

    added = fill_env(env)

    text = env.read_text(encoding="utf-8")
    assert text.startswith(
        "# Neo4j credentials\nNEO4J_PASS=secret\nLANGFUSE_SALT=my-own-salt\n"
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-mine\n"
    )
    assert "LANGFUSE_SALT" not in added
    assert "LANGFUSE_INIT_PROJECT_PUBLIC_KEY" not in added
    # The backend key follows the init key that is already set.
    assert read_env(env)["LANGFUSE_PUBLIC_KEY"] == "pk-lf-mine"


def test_fills_keys_that_are_present_but_empty(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LANGFUSE_SALT=\nOTHER=1\n", encoding="utf-8")

    added = fill_env(env)

    values = read_env(env)
    assert "LANGFUSE_SALT" in added
    assert values["LANGFUSE_SALT"] == added["LANGFUSE_SALT"] != ""
    assert env.read_text(encoding="utf-8").count("LANGFUSE_SALT=") == 1
    assert values["OTHER"] == "1"


def test_appends_on_a_new_line_when_the_file_lacks_a_final_newline(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OTHER=1", encoding="utf-8")

    fill_env(env)

    assert read_env(env)["OTHER"] == "1"
