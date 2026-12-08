"""Load the versioned Prompt Sets, one YAML file per Property: config/prompts/<property>.yaml."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import yaml
from core.doi import normalize_doi
from core.property_analysis import ANSWER_FORMAT, Property, PropertyAnswer
from pydantic import BaseModel, Field, field_validator, model_validator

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
    version: int = Field(ge=1, description="Raise by hand when the meaning of the prompt changes.")
    instructions: str = Field(min_length=1)
    examples: list[FewShotExample] = Field(default_factory=list)
    retrieval_queries: list[str] = Field(
        default_factory=list, description="Search texts for the Retrieval Method."
    )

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
        return f"v{self.version}+{self.fingerprint()}"

    def excluded_dois(self) -> set[str]:
        return {example.source_doi for example in self.examples if example.source_doi}


def load_prompt_set(path: str | Path) -> PromptSet:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    try:
        return PromptSet.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_prompt_sets(
    directory: str | Path, properties: Iterable[Property] | None = None
) -> dict[Property, PromptSet]:
    directory = Path(directory)
    prompt_sets: dict[Property, PromptSet] = {}
    for prop in properties or list(Property):
        path = directory / f"{prop.value}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"no Prompt Set for {prop.value}: {path}")
        prompt_set = load_prompt_set(path)
        if prompt_set.property is not prop:
            raise ValueError(f"{path}: declares property {prompt_set.property.value}")
        prompt_sets[prop] = prompt_set
    return prompt_sets


def excluded_dois(prompt_sets: Iterable[PromptSet]) -> set[str]:
    """Documents that appear in any few-shot example and must not be scored."""
    return {doi for prompt_set in prompt_sets for doi in prompt_set.excluded_dois()}
