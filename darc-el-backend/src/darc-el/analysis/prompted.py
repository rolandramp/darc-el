"""Prompted Method: few-shot prompts over a Markdown Rendition, page by page, then merged."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from corpus import (
    Page,
    RenditionDocument,
    RenditionStore,
    SourceText,
    without_figure_blocks,
)
from indexing import RetrievedChunk
from pydantic import BaseModel, Field
from vocabulary import Property, Rendition

from .asker import AskError, PropertyAsker
from .evidence import EvidenceChecker
from .models import (
    Evidence,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    Statement,
)
from .prompt_sets import PromptSet
from .units import normalize_value


class PageOutcome(BaseModel):
    """What the model said about one page; kept for Prompt Trials and debugging."""

    page: int
    answer: PropertyAnswer | None = None
    error: str | None = None


class MethodResult(BaseModel):
    """What an Analysis Method found for one Property in one Document, and how."""

    finding: PropertyFinding
    file_name: str = Field(description="PDF file name of the Document.")
    calls: int = Field(description="Model calls made (pages for Prompted, 1 for Retrieval).")
    failed_calls: int = 0
    pages: list[PageOutcome] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    back_matter_from: int | None = None


class _Source:
    """A piece of text the model was shown, with its page, for checking quotes."""

    def __init__(self, page: int, text: str) -> None:
        self.page = page
        self.checker = EvidenceChecker(text)
        papers_own = without_figure_blocks(text)
        self.has_figure_values = papers_own != text
        self.papers_own = EvidenceChecker(papers_own) if self.has_figure_values else self.checker


def _evidence(quote: str, sources: list[_Source]) -> Evidence:
    for source in sources:
        if source.papers_own.contains(quote):
            return Evidence(quote=quote, page=source.page, verified=True)
    for source in sources:
        if source.has_figure_values and source.checker.contains(quote):
            return Evidence(quote=quote, page=source.page, verified=True, from_figure=True)
    return Evidence(quote=quote, page=sources[0].page if len(sources) == 1 else None)


def answer_to_finding(
    doi: str, prop: Property, answer: PropertyAnswer, sources: list[tuple[int, str]]
) -> PropertyFinding:
    """Turn one model answer into a Finding; each quote is checked against the (page, text)
    sources the model was shown and gets the page it was found on."""
    checked = [_Source(page, text) for page, text in sources]
    values = [
        PropertyValue(
            quantity=v.quantity,
            value=v.value,
            unit=v.unit,
            normalized_value=normalize_value(v.quantity, v.value, v.unit),
            material=v.material,
            conditions=v.conditions,
            evidence=_evidence(v.evidence, checked),
        )
        for v in answer.values
    ]
    statement = None
    if answer.statement and answer.statement_evidence:
        statement = Statement(
            text=answer.statement, evidence=_evidence(answer.statement_evidence, checked)
        )
    return PropertyFinding(
        doi=doi, property=prop, reported=answer.reported, values=values, statement=statement
    )


def _value_key(value: PropertyValue) -> tuple:
    number = value.normalized_value if value.normalized_value is not None else value.value
    rounded = round(number, 6) if number is not None else value.evidence.quote.casefold()
    return (value.quantity, rounded, (value.material or "").strip().casefold())


def _strength(evidence: Evidence) -> int:
    """The paper's own text before values read from a figure, before a quote not found."""
    return 0 if not evidence.verified else 1 if evidence.from_figure else 2


def merge_findings(doi: str, prop: Property, parts: list[PropertyFinding]) -> PropertyFinding:
    """Union of the parts: Reported if any part is; values de-duplicated, best evidence first."""
    values: dict[tuple, PropertyValue] = {}
    for part in parts:
        for value in part.values:
            key = _value_key(value)
            kept = values.get(key)
            if kept is None or _strength(value.evidence) > _strength(kept.evidence):
                values[key] = value
    statements = [part.statement for part in parts if part.statement]
    statement = max(statements, key=lambda s: _strength(s.evidence), default=None)
    return PropertyFinding(
        doi=doi,
        property=prop,
        reported=any(part.reported for part in parts),
        values=list(values.values()),
        statement=statement,
    )


class PromptedMethod:
    retrieval = None  # it searches nothing: the model is asked about every page

    def __init__(self, asker: PropertyAsker, renditions: RenditionStore) -> None:
        self.asker = asker
        self.renditions = renditions
        self._document: RenditionDocument | None = None

    def _read(self, doi: str, rendition: Rendition) -> RenditionDocument:
        # A run asks about several Properties of the same Document in a row.
        cached = self._document
        if cached is None or cached.doi != doi or cached.rendition is not rendition:
            cached = self._document = self.renditions.read(doi, rendition)
        return cached

    def source_text(self, doi: str, rendition: Rendition) -> SourceText:
        """The text `find` puts to the model. FileNotFoundError without the Rendition, or when no
        page of it has text: "not reported" would be a claim about a text the model never saw."""
        document = self._read(doi, rendition)
        if not document.pages:
            raise FileNotFoundError(
                f"the {rendition.value} Rendition of {doi} has no page with text to analyse"
            )
        return document.source_text

    def find(
        self,
        doi: str,
        rendition: Rendition,
        prompt_set: PromptSet,
        on_page: Callable[[PageOutcome], None] | None = None,
    ) -> MethodResult:
        document = self._read(doi, rendition)
        prop = prompt_set.property
        parts: list[PropertyFinding] = []
        outcomes: list[PageOutcome] = []
        for page in document.pages:
            outcome = self._ask_page(prompt_set, page)
            outcomes.append(outcome)
            if outcome.answer is not None:
                parts.append(
                    answer_to_finding(
                        document.doi, prop, outcome.answer, [(page.number, page.text)]
                    )
                )
            if on_page:
                on_page(outcome)
        if not parts and outcomes:
            raise AskError(f"no page of {document.doi} gave a usable answer: {outcomes[0].error}")
        return MethodResult(
            finding=merge_findings(document.doi, prop, parts),
            file_name=Path(document.path).stem + ".pdf",
            calls=len(outcomes),
            failed_calls=sum(1 for o in outcomes if o.error),
            pages=outcomes,
            back_matter_from=document.back_matter_from,
        )

    def _ask_page(self, prompt_set: PromptSet, page: Page) -> PageOutcome:
        try:
            answer = self.asker.ask(prompt_set, page.text, page=page.number)
            return PageOutcome(page=page.number, answer=answer)
        except AskError as exc:
            return PageOutcome(page=page.number, error=str(exc))
