"""Fill in the secrets and settings that are missing from the root .env.

`make env` runs this (and its alias, `make langfuse-env`). It reads the root .env (and creates it if
missing). Every key that is absent or empty gets a value: absent keys are
appended and empty ones are filled in where they are. A key that already has a
value is never changed, so running it again adds nothing. LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY stay empty when their init keys are already set: that is how
tracing is turned off.

The values cover the UI's Django secret key and the self-hosted Langfuse stack (compose.langfuse.yml):
its service secrets, the headless-init org, project, API keys and admin user,
and the backend's LANGFUSE_* settings, which reuse the init API keys.

Standard library only, so it runs on any machine with uv, Windows included.
"""

from __future__ import annotations

import re
import secrets
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

ROOT_ENV = Path(__file__).resolve().parents[1] / ".env"

ADMIN_EMAIL = "admin@darc-el.local"


def _token() -> str:
    # URL-safe characters only: the Postgres password is embedded in DATABASE_URL, and
    # .env and compose give `$`, quotes and `#` a meaning of their own.
    return secrets.token_urlsafe(32)


# Key -> how to produce its value. Order is the order keys are appended in.
# A generator receives the values decided so far, so the backend keys can
# follow the init keys (whether those were already set or just generated).
_GENERATORS: dict[str, Callable[[dict[str, str]], str]] = {
    # Signs what the UI hands to browsers.
    "DJANGO_SECRET_KEY": lambda _: _token(),
    # Langfuse service secrets.
    "LANGFUSE_POSTGRES_PASSWORD": lambda _: _token(),
    "LANGFUSE_SALT": lambda _: _token(),
    "LANGFUSE_ENCRYPTION_KEY": lambda _: secrets.token_hex(32),
    "LANGFUSE_NEXTAUTH_SECRET": lambda _: _token(),
    "LANGFUSE_CLICKHOUSE_PASSWORD": lambda _: _token(),
    "LANGFUSE_REDIS_AUTH": lambda _: _token(),
    "LANGFUSE_MINIO_ROOT_PASSWORD": lambda _: _token(),
    # Headless init: created by langfuse-web at startup.
    "LANGFUSE_INIT_ORG_ID": lambda _: "darc-el",
    "LANGFUSE_INIT_ORG_NAME": lambda _: "DARC-EL",
    "LANGFUSE_INIT_PROJECT_ID": lambda _: "darc-el",
    "LANGFUSE_INIT_PROJECT_NAME": lambda _: "darc-el",
    "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": lambda _: f"pk-lf-{uuid.uuid4()}",
    "LANGFUSE_INIT_PROJECT_SECRET_KEY": lambda _: f"sk-lf-{uuid.uuid4()}",
    "LANGFUSE_INIT_USER_EMAIL": lambda _: ADMIN_EMAIL,
    "LANGFUSE_INIT_USER_NAME": lambda _: "Admin",
    "LANGFUSE_INIT_USER_PASSWORD": lambda _: _token(),
    # Backend tracing settings. compose.yml overrides the base URL in the container.
    "LANGFUSE_PUBLIC_KEY": lambda v: v["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"],
    "LANGFUSE_SECRET_KEY": lambda v: v["LANGFUSE_INIT_PROJECT_SECRET_KEY"],
    "LANGFUSE_BASE_URL": lambda _: "http://localhost:3000",
}

# Emptying these backend keys turns tracing off (see the README). Backend key -> init key.
_TRACING_KEYS = {
    "LANGFUSE_PUBLIC_KEY": "LANGFUSE_INIT_PROJECT_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY": "LANGFUSE_INIT_PROJECT_SECRET_KEY",
}


# A quoted value, which a `#` may follow at once, or an unquoted one that ends where
# whitespace and `#` start a comment.
# Compose reads all of `KEY= #text` and `KEY= # text` as a value. The first is kept as one here,
# the second is taken for an empty value with a comment, which it can only be meant as.
_VALUE = re.compile(
    r"""\s*(?:(?P<quote>["'])(?P<quoted>.*?)(?P=quote)|(?P<plain>\#\S.*?|.*?))\s*(?P<comment>(?(quote)|(?<=\s))\#.*)?"""
)


def _parse(line: str) -> tuple[str, str, str] | None:
    """Return (key, unquoted value, comment) for a KEY=VALUE line, else None."""
    stripped = line.strip().lstrip("\ufeff")
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, _, value = stripped.partition("=")
    key = key.removeprefix("export ").strip()
    match = _VALUE.fullmatch(value)
    assert match is not None  # `plain` matches anything.
    return (
        key,
        (match["quoted"] or match["plain"] or "").strip(),
        match["comment"] or "",
    )


def fill_env(path: Path) -> dict[str, str]:
    """Give every missing or empty key of `_GENERATORS` in `path` a value.

    The backend's tracing keys stay empty when their init key was already set; one that
    holds only a comment gets quotes, so that compose reads it as empty too. Returns the
    keys it set, with their values. All other lines are written back unchanged.
    """
    text = path.read_text(encoding="utf-8", newline="") if path.exists() else ""
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text else "\n"

    current: dict[str, str] = {}
    empty_at: dict[str, int] = {}
    comments: dict[str, str] = {}
    for index, line in enumerate(lines):
        parsed = _parse(line)
        if parsed is None:
            continue
        key, value, comment = parsed
        current[key] = value
        if not value:
            # The last line of a repeated key is the one that counts.
            empty_at[key] = index
            comments[key] = comment

    added: dict[str, str] = {}
    to_append: list[str] = []
    for key, generate in _GENERATORS.items():
        if current.get(key):
            continue
        init_key = _TRACING_KEYS.get(key)
        if key in empty_at and init_key and init_key not in added:
            # The init key was there before this run: tracing was turned off. Compose reads
            # `KEY= # text` as a value, so quotes make the line empty for it too.
            if comments[key]:
                index = empty_at[key]
                ending = lines[index][len(lines[index].rstrip("\r\n")) :]
                lines[index] = f'{key}="" {comments[key]}{ending}'
            continue
        value = generate(current)
        current[key] = value
        added[key] = value
        entry = f"{key}={value}"
        if key in empty_at:
            index = empty_at[key]
            ending = lines[index][len(lines[index].rstrip("\r\n")) :] or newline
            lines[index] = f"{entry} {comments[key]}".rstrip() + ending
        else:
            to_append.append(entry + newline)

    if to_append:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += newline
        header = [newline] if lines else []
        header.append(f"# Added by make env{newline}")
        lines.extend(header + to_append)

    if "".join(lines) != text:
        path.write_text("".join(lines), encoding="utf-8", newline="")
    return added


def main() -> int:
    try:
        added = fill_env(ROOT_ENV)
    except UnicodeDecodeError as error:
        line = error.object[: error.start].count(b"\n") + 1
        print(
            f"{ROOT_ENV}: line {line} is not UTF-8. Save the file as UTF-8 and run this again; "
            "nothing was changed.",
            file=sys.stderr,
        )
        return 1
    if not added:
        print(f"{ROOT_ENV}: nothing to add.")
    else:
        print(f"{ROOT_ENV}: added {', '.join(added)}")
    parsed = filter(
        None, map(_parse, ROOT_ENV.read_text(encoding="utf-8").splitlines())
    )
    current = {key: value for key, value, _ in parsed}
    off = {key: init for key, init in _TRACING_KEYS.items() if not current.get(key)}
    if off:
        print(
            f"Tracing is off: {', '.join(off)} left empty. To turn it on, copy the value of "
            f"{', '.join(off.values())}."
        )
    print()
    print(
        "Langfuse login (http://localhost:3000): LANGFUSE_INIT_USER_EMAIL and "
        "LANGFUSE_INIT_USER_PASSWORD in that file."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
