"""Load the versioned Prompt Sets, one YAML file per Property: config/prompts/<property>.yaml."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml
from infra.doi import normalize_doi
from infra.errors import Conflict, NotFound
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from vocabulary import Property

from .models import ANSWER_FORMAT, PropertyAnswer

logger = logging.getLogger(__name__)

PROMPTS_DIR_ENV = "PROMPTS_DIR"
DEFAULT_PROMPTS_DIR = "/app/config/prompts"


def resolve_prompts_dir() -> Path:
    return Path(os.getenv(PROMPTS_DIR_ENV, "").strip() or DEFAULT_PROMPTS_DIR)


def _squash(text: str) -> str:
    return " ".join(text.split())


class FewShotExample(BaseModel):
    source_doi: str | None = Field(
        description=(
            "Document the example text comes from; it is excluded from Benchmark scoring. "
            "Must be given explicitly: null marks a constructed example that quotes no paper."
        )
    )
    text: str = Field(min_length=1)
    answer: PropertyAnswer

    @field_validator("source_doi")
    @classmethod
    def _normalize(cls, value: str | None) -> str | None:
        return None if value is None else normalize_doi(value)


class PromptSet(BaseModel):
    property: Property
    instructions: str = Field(min_length=1)
    examples: list[FewShotExample] = Field(default_factory=list)
    retrieval_queries: list[str] = Field(
        default_factory=list, description="Search texts for the Retrieval Method."
    )

    # The `version` key of files written before versions were numbered by the store; kept
    # only for the file-based version_tag() until runs read versions from the repository.
    _file_version: int = PrivateAttr(default=1)

    @model_validator(mode="wrap")
    @classmethod
    def _drop_version_key(cls, data: Any, handler: Any) -> "PromptSet":
        """Old files still carry a hand-set `version`; it is accepted and ignored."""
        file_version = 1
        if isinstance(data, dict) and "version" in data:
            data = dict(data)
            raw = data.pop("version")
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                file_version = raw
        prompt_set = handler(data)
        prompt_set._file_version = file_version
        return prompt_set

    @model_validator(mode="after")
    def _examples_fit(self) -> "PromptSet":
        for number, example in enumerate(self.examples, start=1):
            example.answer.check_for(self.property)
            if (
                self.property is Property.ECONOMIC_VIABILITY
                and example.answer.reported
                and not example.answer.assessment
            ):
                raise ValueError(f"example {number}: a reported example needs an assessment")
            text = _squash(example.text)
            for quote in example.answer.evidence_quotes():
                if _squash(quote) not in text:
                    raise ValueError(
                        f"example {number}: evidence {quote!r} is not a quote from its text"
                    )
        return self

    def fingerprint(self) -> str:
        """Hash of the content, so a run records exactly which prompt it used."""
        content = self.model_dump(mode="json") | {"answer_format": ANSWER_FORMAT}
        canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def version_tag(self) -> str:
        """Transitional tag for Prompt Sets read from files; see PromptSetVersion.tag."""
        return f"v{self._file_version}+{self.fingerprint()}"

    def excluded_dois(self) -> set[str]:
        return {example.source_doi for example in self.examples if example.source_doi}


def parse_prompt_set(text: str, prop: Property | None = None, source: str = "") -> PromptSet:
    """Validate the YAML text of a Prompt Set; with prop, it must declare that Property."""
    prefix = f"{source}: " if source else ""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{prefix}not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{prefix}expected a mapping at the top level")
    try:
        prompt_set = PromptSet.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"{prefix}{exc}") from exc
    if prop is not None and prompt_set.property is not prop:
        raise ValueError(f"{prefix}declares property {prompt_set.property.value}")
    return prompt_set


def load_prompt_set(path: str | Path) -> PromptSet:
    path = Path(path)
    return parse_prompt_set(path.read_text(encoding="utf-8"), source=str(path))


def prompt_set_path(directory: str | Path, prop: Property) -> Path:
    return Path(directory) / f"{prop.value}.yaml"


def load_prompt_sets(
    directory: str | Path, properties: Iterable[Property] | None = None
) -> dict[Property, PromptSet]:
    directory = Path(directory)
    prompt_sets: dict[Property, PromptSet] = {}
    for prop in properties or list(Property):
        path = prompt_set_path(directory, prop)
        if not path.exists():
            raise FileNotFoundError(f"no Prompt Set for {prop.value}: {path}")
        prompt_sets[prop] = parse_prompt_set(
            path.read_text(encoding="utf-8"), prop, source=str(path)
        )
    return prompt_sets


def excluded_dois(prompt_sets: Iterable[PromptSet]) -> set[str]:
    """Documents that appear in any few-shot example and must not be scored."""
    return {doi for prompt_set in prompt_sets for doi in prompt_set.excluded_dois()}


class PromptSetConflict(Conflict):
    """The Prompt Set changed since the editor loaded it (a newer version, or a changed file)."""


class PromptSetNotFound(NotFound):
    """The Property has no Prompt Set, or no version with that number."""


# -- versions -------------------------------------------------------------------------------------


class PromptSetVersion(BaseModel):
    """One immutable, numbered version of a Property's Prompt Set, as stored."""

    property: Property
    number: int = Field(ge=1)
    text: str = Field(description="The YAML as stored: comments kept, final newline.")
    fingerprint: str
    created_at: str
    note: str | None = None
    prompt_set: PromptSet

    @property
    def tag(self) -> str:
        return f"v{self.number}+{self.fingerprint}"


class SaveResult(BaseModel):
    """What a save did: `created` is False when the text equalled the latest version."""

    version: PromptSetVersion
    created: bool
    previous: PromptSetVersion | None = None


class PromptSetRepository(Protocol):
    """The append-only version history of every Property's Prompt Set; the latest is live."""

    def ensure_seeded(self) -> None: ...

    def list_latest(self) -> list[PromptSetVersion]:
        """The latest version of every Property that has one, in Property order."""
        ...

    def latest(self, prop: Property) -> PromptSetVersion:
        """Raises PromptSetNotFound when the Property has no version."""
        ...

    def history(self, prop: Property) -> list[PromptSetVersion]:
        """Every version, newest first; empty when there is none."""
        ...

    def get(self, prop: Property, number: int) -> PromptSetVersion:
        """Raises PromptSetNotFound when there is no such version."""
        ...

    def save(
        self,
        prop: Property,
        text: str,
        *,
        base_version: int | None = None,
        note: str | None = None,
    ) -> SaveResult:
        """Store text as the next version. ValueError when it is not a valid Prompt Set for
        prop, PromptSetConflict when base_version is given and is not the latest number;
        nothing is written then. Text equal to the latest is a no-op (`created=False`)."""
        ...


def normalize_text(text: str) -> str:
    """The text as stored: `\\n` newlines, ending in a newline."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text if text.endswith("\n") else text + "\n"


def prepare_save(prop: Property, text: str) -> tuple[str, PromptSet]:
    """Normalize and validate text for a save; ValueError when it is invalid."""
    text = normalize_text(text)
    return text, parse_prompt_set(text, prop)


def check_base_version(prop: Property, latest: int | None, base_version: int | None) -> None:
    """Refuse a save based on a version that is no longer the latest."""
    if base_version is not None and base_version != (latest or 0):
        current = f"version {latest}" if latest else "no version"
        raise PromptSetConflict(
            f"the {prop.value} Prompt Set is at {current}, not {base_version}; "
            "reload it and edit again"
        )


def new_version(
    prop: Property, number: int, text: str, prompt_set: PromptSet, note: str | None
) -> PromptSetVersion:
    """The next version to store, created now."""
    return PromptSetVersion(
        property=prop,
        number=number,
        text=text,
        fingerprint=prompt_set.fingerprint(),
        created_at=datetime.now(timezone.utc).isoformat(),
        note=note,
        prompt_set=prompt_set,
    )


def not_found(prop: Property, number: int | None = None) -> PromptSetNotFound:
    if number is None:
        return PromptSetNotFound(f"no Prompt Set for {prop.value}")
    return PromptSetNotFound(f"no version {number} of the {prop.value} Prompt Set")


# -- seeding ------------------------------------------------------------------------------------

SEED_NOTE = "seeded from config/prompts"


def read_seed(directory: str | Path, prop: Property) -> PromptSetVersion | None:
    """The first version of prop from its seed file, numbered from the file's `version`
    key (default 1). A missing or invalid file gives None: prop then has no Prompt Set."""
    path = prompt_set_path(directory, prop)
    try:
        text, prompt_set = prepare_save(prop, path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("no seed for the %s Prompt Set: %s", prop.value, exc)
        return None
    except ValueError as exc:
        logger.warning("the %s seed file %s is invalid: %s", prop.value, path, exc)
        return None
    return new_version(prop, prompt_set._file_version, text, prompt_set, SEED_NOTE)


def text_revision(text: str) -> str:
    """Hash of a Prompt Set file's exact text, comments included."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class PromptSetFile(BaseModel):
    """A Prompt Set file as stored: its text, and the Prompt Set if the text is valid."""

    property: Property
    text: str
    revision: str
    prompt_set: PromptSet | None = None
    error: str | None = None

    @property
    def version_tag(self) -> str | None:
        return self.prompt_set.version_tag() if self.prompt_set else None


def read_prompt_set_file(directory: str | Path, prop: Property) -> PromptSetFile:
    """Read one Prompt Set file. An invalid file is still returned, with its error,
    so it can be viewed and fixed; a missing file raises FileNotFoundError."""
    path = prompt_set_path(directory, prop)
    text = path.read_text(encoding="utf-8")
    try:
        prompt_set, error = parse_prompt_set(text, prop), None
    except ValueError as exc:
        prompt_set, error = None, str(exc)
    return PromptSetFile(
        property=prop, text=text, revision=text_revision(text), prompt_set=prompt_set, error=error
    )


def save_prompt_set_file(
    directory: str | Path, prop: Property, text: str, base_revision: str
) -> tuple[PromptSetFile, PromptSetFile]:
    """Replace one Prompt Set file with text, kept as written (comments included).

    Refuses with PromptSetConflict when the file is no longer at base_revision, and with
    ValueError when text is not a valid Prompt Set for prop; nothing is written then.
    Returns the file before and after.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.endswith("\n"):
        text += "\n"
    previous = read_prompt_set_file(directory, prop)
    if previous.revision != base_revision:
        raise PromptSetConflict(
            f"{prop.value}.yaml changed since it was opened "
            f"(revision {previous.revision}, not {base_revision}); reload it and edit again"
        )
    prompt_set = parse_prompt_set(text, prop)
    path = prompt_set_path(directory, prop)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)
    saved = PromptSetFile(
        property=prop, text=text, revision=text_revision(text), prompt_set=prompt_set
    )
    return previous, saved
