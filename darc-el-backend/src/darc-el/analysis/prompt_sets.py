"""Prompt Sets: their model, validation and fingerprint, and the version history they are kept in
(PromptSetRepository; see prompt_store). Files are read only to seed a Property that has no
version yet (config/prompts/<property>.yaml)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml
from infra.doi import normalize_doi
from infra.errors import Conflict, NotFound
from pydantic import BaseModel, Field, field_validator, model_validator
from vocabulary import Property

from .models import ANSWER_FORMAT, PropertyAnswer

logger = logging.getLogger(__name__)

# The highest version number a seed file or a History Zip may bring: far more than any history
# has, and Neo4j can count on from it.
MAX_NUMBER = 2**31 - 1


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

    @model_validator(mode="before")
    @classmethod
    def _drop_version_key(cls, data: Any) -> Any:
        """Old files still carry a hand-set `version`; it is accepted and ignored."""
        if isinstance(data, dict) and "version" in data:
            data = {key: value for key, value in data.items() if key != "version"}
        return data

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

    def excluded_dois(self) -> set[str]:
        return {example.source_doi for example in self.examples if example.source_doi}


def parse_prompt_set(text: str, prop: Property | None = None, source: str = "") -> PromptSet:
    """Validate the YAML text of a Prompt Set; with prop, it must declare that Property."""
    prefix = f"{source}: " if source else ""
    try:
        data = yaml.safe_load(text)
    # Besides YAMLError, PyYAML lets through what its constructors raise for a value that does
    # not fit its tag (KeyError, AttributeError, ...), and RecursionError for deep nesting.
    except Exception as exc:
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


def prompt_set_path(directory: str | Path, prop: Property) -> Path:
    return Path(directory) / f"{prop.value}.yaml"


def excluded_dois(prompt_sets: Iterable[PromptSet]) -> set[str]:
    """Documents that appear in any few-shot example and must not be scored."""
    return {doi for prompt_set in prompt_sets for doi in prompt_set.excluded_dois()}


class PromptSetConflict(Conflict):
    """The Prompt Set changed since the editor loaded it (a newer version, or a changed file)."""


class PromptSetNotFound(NotFound):
    """The Property has no Prompt Set, or, given a number, no version with that number."""

    def __init__(self, prop: Property, number: int | None = None) -> None:
        if number is None:
            super().__init__(f"no Prompt Set for {prop.value}")
        else:
            super().__init__(f"no version {number} of the {prop.value} Prompt Set")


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


class ImportResult(BaseModel):
    """What an import did to one Property."""

    property: Property
    added: list[int] = Field(description="The numbers added, lowest first.")
    skipped: int = Field(description="How many versions were already stored with the same text.")
    latest: int = Field(description="The highest number stored afterwards: the live version.")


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

    def all_versions(self) -> list[PromptSetVersion]:
        """Every version of every Property, by Property, then number."""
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

    def save_many(
        self, texts: Mapping[Property, str], *, note: str | None = None
    ) -> list[SaveResult]:
        """Save each text as with save (without a base_version check), all or nothing: one
        invalid text is a ValueError and nothing is written. Results in the order given."""
        ...

    def import_versions(self, versions: Iterable[PromptSetVersion]) -> list[ImportResult]:
        """Add the versions that are not stored yet, each with its number, date and note, all
        or nothing; see plan_import for the rules and for what versions may hold. Does not
        seed first, or the seed could conflict with them in an empty database. Results for
        the Properties given, in Property order."""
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


def missing_versions(numbers: Iterable[int]) -> list[str]:
    """What is missing between the lowest and the highest number, in words; empty without gaps."""
    present = sorted(numbers)
    missing = []
    # By pairs, not over the whole range: a number can be as high as MAX_NUMBER.
    for number, following in zip(present, present[1:]):
        if following == number + 2:
            missing.append(f"version {number + 1} is missing")
        elif following > number + 2:
            missing.append(f"versions {number + 1} to {following - 1} are missing")
    return missing


# -- import -------------------------------------------------------------------------------------


class ImportConflict(Conflict):
    """An import that was refused as a whole; problems names every conflict and gap."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"nothing was imported: {'; '.join(problems)}")


def plan_import(
    stored: Mapping[Property, Mapping[int, str]], versions: Iterable[PromptSetVersion]
) -> tuple[list[PromptSetVersion], list[ImportResult]]:
    """What importing versions into the stored texts (by Property and number) does: the versions
    to add, and the result for each Property given, both in Property order. A version stored
    with the same text is skipped. ImportConflict when one is stored with another text, or when
    a Property's numbers would have a gap. The versions are as read_history_zip gives them:
    valid, and no number twice for a Property."""
    incoming: dict[Property, dict[int, PromptSetVersion]] = {prop: {} for prop in Property}
    for version in versions:
        incoming[version.property][version.number] = version
    to_add: list[PromptSetVersion] = []
    results: list[ImportResult] = []
    problems: list[str] = []
    for prop, found in incoming.items():
        if not found:
            continue
        texts = stored.get(prop, {})
        problems += [
            f"{prop.value}: version {number} is stored with a different text"
            for number in sorted(found.keys() & texts.keys())
            if found[number].text != texts[number]
        ]
        numbers = found.keys() | texts.keys()
        problems += [
            f"{prop.value}: {gap}, both here and in the import" for gap in missing_versions(numbers)
        ]
        added = sorted(found.keys() - texts.keys())
        to_add += [found[number] for number in added]
        results.append(
            ImportResult(
                property=prop,
                added=added,
                skipped=len(found) - len(added),
                latest=max(numbers),
            )
        )
    if problems:
        raise ImportConflict(problems)
    return to_add, results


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
    return new_version(prop, _seed_number(text), text, prompt_set, SEED_NOTE)


def _seed_number(text: str) -> int:
    """The hand-set `version` key of a seed file, so numbering visibly carries on; default 1."""
    raw = yaml.safe_load(text).get("version")
    valid = isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= MAX_NUMBER
    return raw if valid else 1
