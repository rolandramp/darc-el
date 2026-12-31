"""Tests for scripts/fill_env.py, through fill_env on a real temp file."""

import importlib.util
import re
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "fill_env.py"
_spec = importlib.util.spec_from_file_location("fill_env", _SCRIPT)
assert _spec is not None and _spec.loader is not None
fill_env_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fill_env_module)
fill_env = fill_env_module.fill_env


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
        "DJANGO_SECRET_KEY",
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


def test_adds_the_django_key_to_an_env_that_has_only_the_langfuse_keys(tmp_path):
    env = tmp_path / ".env"
    fill_env(env)
    lines = env.read_text(encoding="utf-8").splitlines(keepends=True)
    old = "".join(line for line in lines if not line.startswith("DJANGO_"))
    env.write_text(old, encoding="utf-8")

    added = fill_env(env)

    text = env.read_text(encoding="utf-8")
    assert list(added) == ["DJANGO_SECRET_KEY"]
    # `$`, quotes and `#` would change the value in .env or in compose.
    assert re.fullmatch(r"[A-Za-z0-9_-]{40,}", added["DJANGO_SECRET_KEY"])
    assert text.startswith(old)
    heading = [line for line in text.splitlines() if line.startswith("#")][-1]
    assert "langfuse" not in heading.lower()


def test_keeps_a_django_key_that_is_already_set(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DJANGO_SECRET_KEY=my-own-key\n", encoding="utf-8")

    added = fill_env(env)

    assert "DJANGO_SECRET_KEY" not in added
    assert read_env(env)["DJANGO_SECRET_KEY"] == "my-own-key"


def test_fills_in_an_empty_django_key_where_it_stands(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DJANGO_SECRET_KEY=\nOTHER=1\n", encoding="utf-8")

    added = fill_env(env)

    first, second = env.read_text(encoding="utf-8").splitlines()[:2]
    assert first == f"DJANGO_SECRET_KEY={added['DJANGO_SECRET_KEY']}"
    assert second == "OTHER=1"


def test_generates_every_key_that_compose_refuses_to_start_without(tmp_path):
    root = _SCRIPT.parents[1]
    required = set()
    for name in ("compose.yml", "compose.langfuse.yml"):
        text = (root / name).read_text(encoding="utf-8")
        required.update(re.findall(r"\$\{(\w+):\?run make env\}", text))

    added = fill_env(tmp_path / ".env")

    # Without its line in compose.yml the UI would start with another random key each time.
    assert "DJANGO_SECRET_KEY" in required
    assert required <= set(added)


def test_tracing_that_was_turned_off_stays_off(tmp_path):
    env = tmp_path / ".env"
    text = (
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-mine\n"
        "LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-mine\n"
        "LANGFUSE_PUBLIC_KEY=\n"
        "LANGFUSE_SECRET_KEY=\n"
    )
    env.write_text(text, encoding="utf-8")

    added = fill_env(env)

    assert not {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"} & set(added)
    assert env.read_text(encoding="utf-8").startswith(text)
    assert "DJANGO_SECRET_KEY" in added


def test_tracing_is_on_in_a_fresh_copy_of_the_example(tmp_path):
    env = tmp_path / ".env"
    example = _SCRIPT.parents[1] / ".env.example"
    env.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")

    fill_env(env)

    values = read_env(env)
    assert (
        values["LANGFUSE_PUBLIC_KEY"]
        == values["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"]
        != ""
    )
    assert (
        values["LANGFUSE_SECRET_KEY"]
        == values["LANGFUSE_INIT_PROJECT_SECRET_KEY"]
        != ""
    )


@pytest.mark.parametrize(
    "empty", [" # note", "\t# note", '"" # note', '""# note', '"  "', '"" # "x"']
)
def test_fills_in_a_value_that_holds_only_a_comment_or_spaces(tmp_path, empty):
    env = tmp_path / ".env"
    env.write_text(f"DJANGO_SECRET_KEY={empty}\n", encoding="utf-8")

    added = fill_env(env)

    first = env.read_text(encoding="utf-8").splitlines()[0]
    assert "DJANGO_SECRET_KEY" in added
    # A comment stays, after a space: compose reads the value without it.
    comment = empty[empty.index("#") :] if "#" in empty else ""
    assert first == f"DJANGO_SECRET_KEY={added['DJANGO_SECRET_KEY']} {comment}".rstrip()


# Checked with `docker compose config`: each of these is a value, "#abc" included.
@pytest.mark.parametrize(
    "value",
    [
        "#abc",
        " #abc",
        " #abc # note",
        "a#b",
        'a"#b',
        "abc # note",
        '"my key" # say "hi"',
        "'abc'",
    ],
)
def test_never_changes_a_value_that_compose_reads_as_set(tmp_path, value):
    env = tmp_path / ".env"
    env.write_text(f"DJANGO_SECRET_KEY={value}\n", encoding="utf-8")

    added = fill_env(env)

    assert "DJANGO_SECRET_KEY" not in added
    assert env.read_text(encoding="utf-8").startswith(f"DJANGO_SECRET_KEY={value}\n")


def test_the_backend_key_follows_an_init_key_without_its_comment(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-mine # ours\n", encoding="utf-8"
    )

    assert fill_env(env)["LANGFUSE_PUBLIC_KEY"] == "pk-lf-mine"


def test_a_run_does_not_show_the_langfuse_password(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    monkeypatch.setattr(fill_env_module, "ROOT_ENV", env)

    assert fill_env_module.main() == 0

    values = read_env(env)
    out = capsys.readouterr().out
    assert "LANGFUSE_INIT_USER_PASSWORD" in out
    assert values["LANGFUSE_INIT_USER_PASSWORD"] not in out


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16"])
def test_an_env_that_is_not_utf_8_is_refused_and_kept(
    tmp_path, monkeypatch, capsys, encoding
):
    env = tmp_path / ".env"
    line = 2 if encoding == "cp1252" else 1
    before = "OTHER=1\n# für uns\n".encode(encoding)
    env.write_bytes(before)
    monkeypatch.setattr(fill_env_module, "ROOT_ENV", env)

    assert fill_env_module.main() == 1

    assert f"line {line} is not UTF-8" in capsys.readouterr().err
    assert env.read_bytes() == before


def test_tracing_keys_with_only_a_comment_become_empty_for_compose_too(tmp_path):
    env = tmp_path / ".env"
    fill_env(env)
    text = env.read_text(encoding="utf-8")
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        text = re.sub(rf"^{key}=.*$", f"{key}= # off", text, flags=re.MULTILINE)
    env.write_text(text, encoding="utf-8")

    assert fill_env(env) == {}

    # compose reads `KEY= # off` as the value "# off", which would leave tracing on.
    lines = env.read_text(encoding="utf-8").splitlines()
    assert 'LANGFUSE_PUBLIC_KEY="" # off' in lines
    assert 'LANGFUSE_SECRET_KEY="" # off' in lines


def test_each_tracing_key_follows_its_own_init_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-mine\nLANGFUSE_PUBLIC_KEY=\nLANGFUSE_SECRET_KEY=\n",
        encoding="utf-8",
    )

    added = fill_env(env)

    assert "LANGFUSE_PUBLIC_KEY" not in added
    assert added["LANGFUSE_SECRET_KEY"] == added["LANGFUSE_INIT_PROJECT_SECRET_KEY"]


def test_fills_in_the_last_of_repeated_empty_lines_the_one_that_counts(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DJANGO_SECRET_KEY=\nDJANGO_SECRET_KEY=\n", encoding="utf-8")

    added = fill_env(env)

    assert read_env(env)["DJANGO_SECRET_KEY"] == added["DJANGO_SECRET_KEY"]


def test_a_run_says_when_tracing_is_off(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    monkeypatch.setattr(fill_env_module, "ROOT_ENV", env)
    fill_env_module.main()
    assert "Tracing is off" not in capsys.readouterr().out
    text = env.read_text(encoding="utf-8")
    env.write_text(
        re.sub(
            r"^LANGFUSE_SECRET_KEY=.*$",
            "LANGFUSE_SECRET_KEY=",
            text,
            flags=re.MULTILINE,
        ),
        encoding="utf-8",
    )

    fill_env_module.main()

    out = capsys.readouterr().out
    assert "Tracing is off" in out
    assert "LANGFUSE_INIT_PROJECT_SECRET_KEY" in out


def test_keeps_windows_line_endings(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"OTHER=1\r\nDJANGO_SECRET_KEY=\r\n")

    fill_env(env)

    content = env.read_bytes()
    assert content.startswith(b"OTHER=1\r\n")
    assert content.count(b"\n") == content.count(b"\r\n")
