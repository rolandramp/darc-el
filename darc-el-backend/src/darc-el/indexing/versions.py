"""Chunk versions: the named ways of cutting Chunks declared in config/chunking.yaml."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from infra.llm import validation_message
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .chunks import CUTTERS
from .cleanup import CLEANUP_REVISION
from .context import CONTEXT_REVISION

CHUNK_VERSIONS_PATH_ENV = "CHUNKING_PATH"
DEFAULT_CHUNK_VERSIONS_PATH = "/app/config/chunking.yaml"


class _VersionEntry(BaseModel):
    """A version as declared in the file, under its name."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    cutter: Literal["window", "structure"]
    size: int = Field(ge=1, description="Most characters in a Chunk.")
    overlap: int = Field(ge=0, description="Characters repeated from the Chunk before.")
    cleanup: bool = Field(
        description="Leave out repeated page headers and footers, and references without a heading."
    )
    context: bool = Field(description="Embed the paper's title and the section before the text.")

    @model_validator(mode="after")
    def check(self) -> _VersionEntry:
        if self.overlap >= self.size:
            raise ValueError(f"overlap {self.overlap} must be below size {self.size}")
        return self


class ChunkVersion(_VersionEntry):
    """One way of cutting Chunks. The name is only a label; the effective values identify it."""

    name: str

    def effective_values(self) -> dict[str, Any]:
        """Everything that decides which Chunks a page gives and what is embedded for them. An
        option adds its revision only when it is on, so versions without it keep their Chunks."""
        values: dict[str, Any] = {
            "cutter": self.cutter,
            "revision": CUTTERS[self.cutter].revision,
            "size": self.size,
            "overlap": self.overlap,
            "cleanup": self.cleanup,
            "context": self.context,
        }
        if self.cleanup:
            values["cleanup_revision"] = CLEANUP_REVISION
        if self.context:
            values["context_revision"] = CONTEXT_REVISION
        return values

    @property
    def settings(self) -> str:
        """The effective values as text. The first `window` cutter without options keeps the
        form stored Findings were recorded with, so that they stay reusable."""
        values = self.effective_values()
        plain = not (self.cleanup or self.context)
        if self.cutter == "window" and values["revision"] == 1 and plain:
            return f"{self.size}/{self.overlap}"
        shown = {True: "on", False: "off"}
        cutter = values.pop("cutter")
        return ";".join(
            [cutter] + [f"{k}={shown[v] if isinstance(v, bool) else v}" for k, v in values.items()]
        )


class ChunkSet(BaseModel):
    """Which Chunks of a Document's Rendition are meant: those one version cut and one embedding
    model embedded. Sets are stored side by side."""

    model_config = ConfigDict(frozen=True)

    version: ChunkVersion
    embedding_model: str

    @property
    def id(self) -> str:
        """Hash of the version's effective values and the embedding model, not of its name.
        Stored with the Chunks: when it changes, they are no longer found."""
        identity = self.version.effective_values() | {"embedding_model": self.embedding_model}
        canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


# The `chunking` field of the requests that cut or search Chunks.
CHUNKING_FIELD = (
    "Name of the Chunk version, as listed by GET /chunk-versions; missing or null = the default."
)


class _VersionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: str
    versions: dict[str, _VersionEntry]

    @model_validator(mode="after")
    def check(self) -> _VersionsFile:
        if self.default not in self.versions:
            names = ", ".join(self.versions) or "none"
            raise ValueError(f"the default '{self.default}' is not one of the versions ({names})")
        return self


@dataclass(frozen=True)
class ChunkVersions:
    """The declared versions by name, and the name of the default."""

    default: str
    versions: Mapping[str, ChunkVersion]

    def get(self, name: str | None = None) -> ChunkVersion:
        """The named version, or the default. ValueError for a name that isn't declared."""
        name = self.default if name is None else name
        if name not in self.versions:
            raise ValueError(f"no Chunk version '{name}'; there are: {', '.join(self.versions)}")
        return self.versions[name]


def resolve_chunk_versions_path() -> Path:
    return Path(os.getenv(CHUNK_VERSIONS_PATH_ENV, "").strip() or DEFAULT_CHUNK_VERSIONS_PATH)


def load_chunk_versions(path: str | Path) -> ChunkVersions:
    """Raises ValueError, naming the version at fault, for a missing or invalid file."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Chunk versions file not found: {path}")
    try:
        file = _VersionsFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML at {path}: {exc}") from exc
    except ValidationError as exc:
        raise ValueError(f"Invalid Chunk versions at {path}: {validation_message(exc)}") from exc
    return ChunkVersions(
        default=file.default,
        versions={
            name: ChunkVersion(name=name, **entry.model_dump())
            for name, entry in file.versions.items()
        },
    )
