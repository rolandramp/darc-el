"""The backend's release version, as declared in pyproject.toml."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE_NAME = "darc-el-backend"
# src/darc-el/infra/version.py -> project root (darc-el-backend/ locally, /app in Docker)
PYPROJECT_PATH = Path(__file__).resolve().parents[3] / "pyproject.toml"


@lru_cache(maxsize=1)
def backend_version() -> str:
    """pyproject.toml wins over installed metadata, which can be stale in a dev checkout."""
    try:
        with PYPROJECT_PATH.open("rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    try:
        return version(PACKAGE_NAME)
    except PackageNotFoundError:
        return "unknown"
