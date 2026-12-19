"""Fill in the Langfuse settings that are missing from the root .env.

`make langfuse-env` runs this. It reads the root .env (and creates it if
missing). Every key that is absent or empty gets a value: absent keys are
appended and empty ones are filled in where they are. A key that already has a
value is never changed, so running it again adds nothing.

The values cover the self-hosted Langfuse stack (docker-compose.langfuse.yml):
its service secrets, the headless-init org, project, API keys and admin user,
and the backend's LANGFUSE_* settings, which reuse the init API keys.

Standard library only, so it runs on any machine with Python, Windows included.
"""

from __future__ import annotations

import secrets
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

ROOT_ENV = Path(__file__).resolve().parents[1] / ".env"

ADMIN_EMAIL = "admin@darc-el.local"


def _token() -> str:
    # URL-safe characters only: the Postgres password is embedded in DATABASE_URL.
    return secrets.token_urlsafe(32)


# Key -> how to produce its value. Order is the order keys are appended in.
# A generator receives the values decided so far, so the backend keys can
# follow the init keys (whether those were already set or just generated).
_GENERATORS: dict[str, Callable[[dict[str, str]], str]] = {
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


def _parse(line: str) -> tuple[str, str] | None:
    """Return (key, unquoted value) for a KEY=VALUE line, else None."""
    stripped = line.strip().lstrip("\ufeff")
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, _, value = stripped.partition("=")
    key = key.removeprefix("export ").strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return key, value


def fill_env(path: Path) -> dict[str, str]:
    """Give every missing or empty Langfuse key in `path` a value.

    Returns the keys it set, with their values. Lines it does not set are
    written back unchanged.
    """
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text else "\n"

    current: dict[str, str] = {}
    empty_at: dict[str, int] = {}
    for index, line in enumerate(lines):
        parsed = _parse(line)
        if parsed is None:
            continue
        key, value = parsed
        current[key] = value
        if not value:
            empty_at.setdefault(key, index)
        else:
            empty_at.pop(key, None)

    added: dict[str, str] = {}
    to_append: list[str] = []
    for key, generate in _GENERATORS.items():
        if current.get(key):
            continue
        value = generate(current)
        current[key] = value
        added[key] = value
        entry = f"{key}={value}"
        if key in empty_at:
            index = empty_at[key]
            ending = lines[index][len(lines[index].rstrip("\r\n")) :] or newline
            lines[index] = entry + ending
        else:
            to_append.append(entry + newline)

    if not added:
        return added

    if to_append:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += newline
        header = [newline] if lines else []
        header.append(f"# Langfuse (added by make langfuse-env){newline}")
        lines.extend(header + to_append)

    path.write_text("".join(lines), encoding="utf-8", newline="")
    return added


def main() -> int:
    added = fill_env(ROOT_ENV)
    if not added:
        print(f"{ROOT_ENV}: every Langfuse key is already set; nothing added.")
    else:
        print(f"{ROOT_ENV}: added {', '.join(added)}")
    current = dict(
        filter(None, map(_parse, ROOT_ENV.read_text(encoding="utf-8").splitlines()))
    )
    print()
    print("Langfuse login (http://localhost:3000):")
    print(f"  email:    {current.get('LANGFUSE_INIT_USER_EMAIL', '')}")
    print(f"  password: {current.get('LANGFUSE_INIT_USER_PASSWORD', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
