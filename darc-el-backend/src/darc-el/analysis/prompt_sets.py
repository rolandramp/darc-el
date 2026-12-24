"""Prompt Sets: their model, validation and fingerprint, and the version history they are kept in
(PromptSetRepository; see prompt_store)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Protocol

import yaml
from infra.doi import normalize_doi
from infra.errors import Conflict, NotFound
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from vocabulary import Property

from .models import ANSWER_FORMAT, AnalysisRun, PropertyAnswer

# The highest version number a History Zip may bring: far more than any history has, and Neo4j
# can count on from it.
MAX_NUMBER = 2**31 - 1

# libyaml's loader first, where PyYAML was built with it: several times faster on a large text.
# Each accepts a few texts that the other refuses, mostly about tabs, and a stored text must
# stay readable, so PyYAML's own loader is tried next.
_YAML_LOADERS = tuple(
    dict.fromkeys((getattr(yaml, "CSafeLoader", yaml.SafeLoader), yaml.SafeLoader))
)

# How many YAML events (roughly, values) a text may have, aliases counted in full. A Prompt Set
# has a few hundred; a text of a few MB, or of a few KB with aliases, can fill the memory.
MAX_YAML_EVENTS = 100_000

# How many characters aliases may add to a text: a long string can be repeated many times too.
MAX_REPEATED_CHARACTERS = 1_000_000

# How deep a text may be nested: a Prompt Set is 6 levels deep. PyYAML's own parser gets very
# slow far down.
MAX_YAML_DEPTH = 100

# How many errors of one invalid Prompt Set its message names: a short text can have thousands.
MAX_NAMED_ERRORS = 20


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
        return self._hash(answer_format=ANSWER_FORMAT)

    def tag_before_numbers(self, number: int) -> str:
        """The tag that runs recorded for this content before they recorded `prompt_numbers`:
        the hash then included the version number, and the ANSWER_FORMAT was 2."""
        return f"v{number}+{self._hash(answer_format=2, version=number)}"

    def _hash(self, **extra: int) -> str:
        content = self.model_dump(mode="json") | extra
        canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def excluded_dois(self) -> set[str]:
        return {example.source_doi for example in self.examples if example.source_doi}


def _load_yaml(text: str) -> Any:
    """The value of a YAML text; ValueError when it is not valid or has too many values."""
    failure: Exception | None = None
    for loader in _YAML_LOADERS:
        try:
            if _has_too_many_values(text, loader):
                break
            return yaml.load(text, Loader=loader)
        # Besides YAMLError, PyYAML lets through what its constructors raise for a value that
        # does not fit its tag (KeyError, AttributeError, ...), and RecursionError for deep
        # nesting.
        except Exception as exc:
            failure = exc
    else:
        raise ValueError(f"not valid YAML: {failure}") from failure
    raise ValueError("too many values for a Prompt Set")


def _has_too_many_values(text: str, loader: Any) -> bool:
    """Counted while parsing, before any value is built. An alias counts as what it repeats."""
    events = characters = 0
    sizes: dict[str, tuple[int, int]] = {}  # of every anchor: its events and characters
    started: list[tuple[str | None, int, int]] = []  # open collections: anchor, counts before
    for event in yaml.parse(text, Loader=loader):
        if isinstance(event, yaml.CollectionStartEvent):
            started.append((event.anchor, events, characters))
            if len(started) > MAX_YAML_DEPTH:
                raise ValueError("nested too deep")
        size = (1, 0)
        if isinstance(event, yaml.AliasEvent):
            size = sizes.get(event.anchor, size)
        elif isinstance(event, yaml.ScalarEvent):
            size = (1, len(event.value))
            if event.anchor is not None:
                sizes[event.anchor] = size
        events += size[0]
        characters += size[1]
        if isinstance(event, yaml.CollectionEndEvent):
            anchor, events_before, characters_before = started.pop()
            if anchor is not None:
                sizes[anchor] = (events - events_before, characters - characters_before)
        if events > MAX_YAML_EVENTS or characters > len(text) + MAX_REPEATED_CHARACTERS:
            return True
    return False


def _first_errors(invalid: ValidationError) -> str:
    """The first MAX_NAMED_ERRORS errors, each with its place, and how many more there are."""
    # include_input would copy the text into every error.
    errors = invalid.errors(include_url=False, include_context=False, include_input=False)
    lines = []
    for error in errors[:MAX_NAMED_ERRORS]:
        place = ".".join(str(part) for part in error["loc"])
        lines.append(f"{place}: {error['msg']}" if place else error["msg"])
    if len(errors) > MAX_NAMED_ERRORS:
        lines.append(f"and {len(errors) - MAX_NAMED_ERRORS} more")
    return "; ".join(lines)


def parse_prompt_set(text: str, prop: Property | None = None, source: str = "") -> PromptSet:
    """Validate the YAML text of a Prompt Set; with prop, it must declare that Property."""
    prefix = f"{source}: " if source else ""
    try:
        data = _load_yaml(text)
    except ValueError as exc:
        raise ValueError(f"{prefix}{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{prefix}expected a mapping at the top level")
    try:
        prompt_set = PromptSet.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{prefix}{_first_errors(exc)}") from exc
    # Not every field refuses an escape that is not Unicode. This does (UnicodeEncodeError is a
    # ValueError); a version stored with one would have no tag.
    prompt_set.fingerprint()
    if prop is not None and prompt_set.property is not prop:
        raise ValueError(f"{prefix}declares property {prompt_set.property.value}")
    return prompt_set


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
    created_at: str
    note: str | None = None
    prompt_set: PromptSet

    @property
    def fingerprint(self) -> str:
        """Calculated on every read, never taken from the stored node, so that it follows
        today's ANSWER_FORMAT."""
        return self.prompt_set.fingerprint()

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

    def all_versions(self, *, seed: bool = True) -> list[PromptSetVersion]:
        """Every version of every Property, by Property, then number. With seed off, only what
        is stored already: reading then never seeds."""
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

    def import_versions(self, versions: Iterable[PromptSetVersion]) -> list[ImportResult]:
        """Add the versions that are not stored yet, each with its number, date and note, all
        or nothing; see plan_import for the rules and for what versions may hold. Does not
        seed first, or the seed could conflict with them in an empty database. Results for
        the Properties given, in Property order."""
        ...


def versions_used(
    repository: PromptSetRepository, runs: Iterable[AnalysisRun]
) -> list[PromptSetVersion]:
    """The Prompt Set Versions that the runs used, without those that are not stored (any more).

    A run stored before the numbers were recorded has only tags, made in another way than
    today's (`PromptSet.tag_before_numbers`)."""
    numbered: set[tuple[Property, int]] = set()
    old_tags: dict[Property, set[str]] = {}
    for run in runs:
        numbered.update(run.prompt_numbers.items())
        for prop, tag in run.prompt_versions.items():
            if prop not in run.prompt_numbers:
                old_tags.setdefault(prop, set()).add(tag)
    versions = []
    for prop, number in sorted(numbered):
        try:
            versions.append(repository.get(prop, number))
        except PromptSetNotFound:
            continue
    for prop, tags in old_tags.items():
        versions += [
            version
            for version in repository.history(prop)
            if version.prompt_set.tag_before_numbers(version.number) in tags
        ]
    return versions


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

    @property
    def response_fields(self) -> dict[str, list[dict[str, str]]]:
        """The 409 answer names every problem: `errors: [{error}]`."""
        return {"errors": [{"error": problem} for problem in self.problems]}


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
