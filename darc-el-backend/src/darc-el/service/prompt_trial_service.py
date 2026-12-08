"""Prompt Trial: run one Prompt Set on one Document and compare with the Ground Truth.

Nothing is stored; this is the loop for tailoring Prompt Sets.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from core.doi import normalize_doi
from core.property_analysis import AnalysisMethod, Property, PropertyFinding, Rendition
from pydantic import BaseModel, Field
from service.ground_truth_service import ExpectedFinding, GroundTruth
from service.prompt_set_service import load_prompt_sets
from service.prompted_method import PageOutcome, PromptedMethod
from service.property_asker import PropertyAsker
from service.rendition_store import RenditionStore


class PromptTrialRequest(BaseModel):
    doi: str
    property: Property
    rendition: Rendition = Rendition.OCR
    method: AnalysisMethod = AnalysisMethod.PROMPTED
    model: str | None = Field(default=None, description="Chat model; empty = the default model.")


class PromptTrialResult(BaseModel):
    doi: str
    property: Property
    method: AnalysisMethod
    rendition: Rendition
    model: str
    prompt_version: str
    finding: PropertyFinding
    expected: ExpectedFinding | None = Field(
        default=None, description="None when the Document is not in the Ground Truth."
    )
    used_as_example: bool = Field(
        description="The Document is a few-shot example source and is excluded from scoring."
    )
    pages: list[PageOutcome]
    back_matter_from: int | None = None
    duration_s: float


class PromptTrialService:
    def __init__(
        self,
        store: RenditionStore,
        prompts_dir: Path,
        asker_factory: Callable[[str | None], PropertyAsker],
        ground_truth: GroundTruth | None = None,
    ) -> None:
        self.store = store
        self.prompts_dir = prompts_dir
        self.asker_factory = asker_factory
        self.ground_truth = ground_truth

    def run(
        self,
        request: PromptTrialRequest,
        on_page: Callable[[PageOutcome], None] | None = None,
    ) -> PromptTrialResult:
        if request.method is not AnalysisMethod.PROMPTED:
            raise ValueError(f"the {request.method.value} method is not available yet")
        doi = normalize_doi(request.doi)
        prompt_set = load_prompt_sets(self.prompts_dir, [request.property])[request.property]
        document = self.store.read(doi, request.rendition)
        asker = self.asker_factory(request.model)

        started = time.monotonic()
        finding, pages = PromptedMethod(asker).find(document, prompt_set, on_page=on_page)
        return PromptTrialResult(
            doi=doi,
            property=request.property,
            method=request.method,
            rendition=request.rendition,
            model=asker.model,
            prompt_version=prompt_set.version_tag(),
            finding=finding,
            expected=self._expected(doi, request.property),
            used_as_example=doi in prompt_set.excluded_dois(),
            pages=pages,
            back_matter_from=document.back_matter_from,
            duration_s=round(time.monotonic() - started, 2),
        )

    def _expected(self, doi: str, prop: Property) -> ExpectedFinding | None:
        if self.ground_truth is None or doi not in self.ground_truth.papers:
            return None
        return self.ground_truth.expected(doi, prop)


def _number(value: float | None) -> str:
    return "?" if value is None else f"{value:g}"


def format_trial(result: PromptTrialResult) -> str:
    """Plain-text report of a trial, for the CLI."""
    finding = result.finding
    lines = [
        f"{result.doi} · {result.property.value} · {result.method.value}/{result.rendition.value}"
        f" · {result.model} · prompt {result.prompt_version} · {result.duration_s}s",
    ]
    if result.used_as_example:
        lines.append("! this Document is a few-shot example source: excluded from the Benchmark")
    errors = [p for p in result.pages if p.error]
    lines.append(
        f"pages asked: {len(result.pages)}, failed: {len(errors)}"
        + (
            f", back matter cut from page {result.back_matter_from}"
            if result.back_matter_from
            else ""
        )
    )
    for outcome in errors:
        lines.append(f"  page {outcome.page}: {outcome.error}")

    lines.append("")
    lines.append(f"FOUND     reported={finding.reported} verified={finding.verified}")
    for value in finding.values:
        mark = "✓" if value.evidence.verified else "✗"
        lines.append(
            f"  {mark} p{value.evidence.page} {value.quantity.value} = {_number(value.value)} "
            f"{value.unit or ''} → {_number(value.normalized_value)}"
            f" | {value.material or '-'} | {value.conditions or '-'}"
        )
        lines.append(f'      "{value.evidence.quote}"')
    if finding.statement:
        mark = "✓" if finding.statement.evidence.verified else "✗"
        lines.append(f"  {mark} p{finding.statement.evidence.page} {finding.statement.text}")
        lines.append(f'      "{finding.statement.evidence.quote}"')

    expected = result.expected
    if expected is None:
        lines.append("EXPECTED  (not in the Ground Truth)")
    elif not expected.known:
        lines.append("EXPECTED  (the Ground Truth has no column for this Property)")
    else:
        lines.append(f"EXPECTED  reported={expected.reported}")
        for quantity, numbers in expected.values.items():
            lines.append(f"  {quantity.value}: {', '.join(_number(n) for n in numbers)}")
    return "\n".join(lines)
