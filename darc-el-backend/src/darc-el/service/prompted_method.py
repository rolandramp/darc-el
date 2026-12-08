"""Prompted Method: few-shot prompts over a Markdown Rendition, page by page, then merged."""

from __future__ import annotations

from collections.abc import Callable

from core.property_analysis import (
    Evidence,
    Property,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    Statement,
)
from pydantic import BaseModel
from service.evidence import EvidenceChecker
from service.prompt_set_service import PromptSet
from service.property_asker import AskError, PropertyAsker
from service.rendition_store import Page, RenditionDocument
from service.units import normalize_value


class PageOutcome(BaseModel):
    """What the model said about one page; kept for Prompt Trials and debugging."""

    page: int
    answer: PropertyAnswer | None = None
    error: str | None = None


def answer_to_finding(
    doi: str, prop: Property, answer: PropertyAnswer, source_text: str, page: int | None
) -> PropertyFinding:
    """Turn one model answer into a Finding, checking every quote against `source_text`."""
    checker = EvidenceChecker(source_text)
    values = [
        PropertyValue(
            quantity=v.quantity,
            value=v.value,
            unit=v.unit,
            normalized_value=normalize_value(v.quantity, v.value, v.unit),
            material=v.material,
            conditions=v.conditions,
            evidence=Evidence(quote=v.evidence, page=page, verified=checker.contains(v.evidence)),
        )
        for v in answer.values
    ]
    statement = None
    if answer.statement and answer.statement_evidence:
        statement = Statement(
            text=answer.statement,
            evidence=Evidence(
                quote=answer.statement_evidence,
                page=page,
                verified=checker.contains(answer.statement_evidence),
            ),
        )
    return PropertyFinding(
        doi=doi, property=prop, reported=answer.reported, values=values, statement=statement
    )


def _value_key(value: PropertyValue) -> tuple:
    number = value.normalized_value if value.normalized_value is not None else value.value
    rounded = round(number, 6) if number is not None else value.evidence.quote.casefold()
    return (value.quantity, rounded, (value.material or "").strip().casefold())


def merge_findings(doi: str, prop: Property, parts: list[PropertyFinding]) -> PropertyFinding:
    """Union of the parts: Reported if any part is; values de-duplicated, verified ones first."""
    values: dict[tuple, PropertyValue] = {}
    for part in parts:
        for value in part.values:
            key = _value_key(value)
            kept = values.get(key)
            if kept is None or (value.evidence.verified and not kept.evidence.verified):
                values[key] = value
    statements = [part.statement for part in parts if part.statement]
    statement = next((s for s in statements if s.evidence.verified), None) or next(
        iter(statements), None
    )
    return PropertyFinding(
        doi=doi,
        property=prop,
        reported=any(part.reported for part in parts),
        values=list(values.values()),
        statement=statement,
    )


class PromptedMethod:
    def __init__(self, asker: PropertyAsker) -> None:
        self.asker = asker

    def find(
        self,
        document: RenditionDocument,
        prompt_set: PromptSet,
        on_page: Callable[[PageOutcome], None] | None = None,
    ) -> tuple[PropertyFinding, list[PageOutcome]]:
        prop = prompt_set.property
        parts: list[PropertyFinding] = []
        outcomes: list[PageOutcome] = []
        for page in document.pages:
            outcome = self._ask_page(prompt_set, page)
            outcomes.append(outcome)
            if outcome.answer is not None:
                parts.append(
                    answer_to_finding(document.doi, prop, outcome.answer, page.text, page.number)
                )
            if on_page:
                on_page(outcome)
        if not parts and outcomes:
            raise AskError(f"no page of {document.doi} gave a usable answer: {outcomes[0].error}")
        return merge_findings(document.doi, prop, parts), outcomes

    def _ask_page(self, prompt_set: PromptSet, page: Page) -> PageOutcome:
        try:
            return PageOutcome(page=page.number, answer=self.asker.ask(prompt_set, page.text))
        except AskError as exc:
            return PageOutcome(page=page.number, error=str(exc))
