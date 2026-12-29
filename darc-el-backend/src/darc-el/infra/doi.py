"""DOI handling: a Document is identified by its DOI."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

import yaml

DOI_OVERRIDES_PATH_ENV = "DOI_OVERRIDES_PATH"
DEFAULT_DOI_OVERRIDES_PATH = "/app/config/doi_overrides.yaml"

_DOI_PREFIX = re.compile(r"^10\.\d{4,9}$")
_RESOLVER_PREFIX = re.compile(r"^(?:https?://)?(?:dx\.)?doi\.org/|^doi:\s*", re.IGNORECASE)


def normalize_doi(raw: str) -> str:
    """Canonical form used as the Document identity: bare DOI, lower case.

    DOIs are case-insensitive, and the corpus writes them in mixed case. A `.` or `..` between
    slashes is refused: HTTP clients resolve it, and the request would reach another route. So is a
    line break, as in a cell with two DOIs: no route's `{doi:path}` matches it.
    """
    doi = _RESOLVER_PREFIX.sub("", raw.strip()).strip()
    prefix, sep, suffix = doi.partition("/")
    if not sep or not suffix or not _DOI_PREFIX.match(prefix):
        raise ValueError(f"not a DOI: {raw!r}")
    if "\n" in doi or "\r" in doi:
        raise ValueError(f"not a DOI: {raw!r}")
    if not {".", ".."}.isdisjoint(suffix.split("/")):
        raise ValueError(f"not a DOI: {raw!r}")
    return doi.lower()


def doi_from_file_stem(stem: str, overrides: Mapping[str, str] | None = None) -> str:
    """DOI of a corpus file, whose name is the DOI with '/' replaced by '_'.

    Only the first '_' is turned back into '/'. A DOI whose suffix itself
    contains '/' can't be recovered from the name and needs an override.
    """
    if overrides and stem in overrides:
        return normalize_doi(overrides[stem])
    prefix, sep, suffix = stem.partition("_")
    if not sep or not _DOI_PREFIX.match(prefix):
        raise ValueError(f"file name does not start with a DOI: {stem!r}")
    return normalize_doi(f"{prefix}/{suffix}")


def resolve_doi_overrides_path() -> Path:
    return Path(os.getenv(DOI_OVERRIDES_PATH_ENV, "").strip() or DEFAULT_DOI_OVERRIDES_PATH)


def load_doi_overrides(path: str | Path) -> dict[str, str]:
    """Read `file stem -> DOI` overrides; a missing file means no overrides."""
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overrides = data.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"{path}: 'overrides' must be a mapping of file stem to DOI")
    return {str(stem): str(doi) for stem, doi in overrides.items()}
