"""Domain models for Property Analysis. Terms follow GLOSSARY.md at the repo root."""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator

# Version of how a Prompt Set is put to the model (message layout, JSON schema, field
# order). It is part of every Prompt Set's fingerprint, so changing the format gives
# new Findings instead of reusing ones asked the old way.
# 2: `reported` moved after the evidence; Economic Viability answers classify the
#    assessment first (ECONOMIC_ASSESSMENTS).
ANSWER_FORMAT = 2

# What an Economic Viability answer rests on. "none" means not reported, whatever
# else the answer says: small models otherwise call any good result "viable".
NO_ASSESSMENT = "none"
ECONOMIC_ASSESSMENTS = (
    "cost or price figure",
    "cost comparison",
    "precious-metal saving",
    NO_ASSESSMENT,
)


class Property(str, Enum):
    """A catalyst characteristic whose reporting the project assesses."""

    OVERPOTENTIAL = "overpotential"
    ACTIVATION_ENERGY = "activation_energy"
    STABILITY = "stability"
    ECONOMIC_VIABILITY = "economic_viability"


class AnalysisMethod(str, Enum):
    PROMPTED = "prompted"
    RETRIEVAL = "retrieval"


class Rendition(str, Enum):
    """Which Markdown Rendition of a Document is read (matches ExtractionMethod values)."""

    PYPDF = "pypdf"
    OCR = "ocr"


class Quantity(str, Enum):
    """A measurable value that is reported for a Property, in its normalized unit."""

    OVERPOTENTIAL_MV = "overpotential_mV"
    ACTIVATION_ENERGY_KJ_MOL = "activation_energy_kJ_mol"
    DURATION_H = "duration_h"
    CYCLES = "cycles"
    PERFORMANCE_LOSS_PCT = "performance_loss_pct"
    CATALYST_LOSS_PCT = "catalyst_loss_pct"


PROPERTY_QUANTITIES: dict[Property, tuple[Quantity, ...]] = {
    Property.OVERPOTENTIAL: (Quantity.OVERPOTENTIAL_MV,),
    Property.ACTIVATION_ENERGY: (Quantity.ACTIVATION_ENERGY_KJ_MOL,),
    Property.STABILITY: (
        Quantity.DURATION_H,
        Quantity.CYCLES,
        Quantity.PERFORMANCE_LOSS_PCT,
        Quantity.CATALYST_LOSS_PCT,
    ),
    # Reported as a qualitative statement, never as a number.
    Property.ECONOMIC_VIABILITY: (),
}

# Properties whose reported values are scored against the Ground Truth; the
# others are scored on whether they are Reported only.
VALUE_SCORED_PROPERTIES = frozenset({Property.OVERPOTENTIAL, Property.STABILITY})


def _check_quantities(prop: Property, quantities: list[Quantity]) -> None:
    allowed = PROPERTY_QUANTITIES[prop]
    wrong = [q.value for q in quantities if q not in allowed]
    if wrong:
        raise ValueError(
            f"quantities {wrong} do not belong to property {prop.value}; "
            f"allowed: {[q.value for q in allowed]}"
        )


# --- What the chat model answers (also the shape of few-shot example answers) ---


class AnswerValue(BaseModel):
    quantity: Quantity
    value: float | None = None
    unit: str | None = None
    material: str | None = None
    conditions: str | None = None
    evidence: str = Field(min_length=1, description="Exact quote from the text.")


class PropertyAnswer(BaseModel):
    """One model answer about one Property for one piece of text."""

    reported: bool
    values: list[AnswerValue] = Field(default_factory=list)
    statement: str | None = None
    statement_evidence: str | None = None
    assessment: str | None = Field(
        default=None,
        description="Economic Viability only: what the statement rests on (ECONOMIC_ASSESSMENTS).",
    )

    @model_validator(mode="after")
    def _consistent(self) -> "PropertyAnswer":
        if self.assessment is not None and self.assessment not in ECONOMIC_ASSESSMENTS:
            raise ValueError(f"assessment must be one of {', '.join(ECONOMIC_ASSESSMENTS)}")
        if self.reported and self.assessment == NO_ASSESSMENT:
            raise ValueError(f"a reported answer cannot have assessment {NO_ASSESSMENT!r}")
        if not self.reported and (self.values or self.statement):
            raise ValueError("an answer that is not reported must not carry values or a statement")
        if self.statement and not self.statement_evidence:
            raise ValueError("a statement needs statement_evidence")
        return self

    def check_for(self, prop: Property) -> None:
        _check_quantities(prop, [v.quantity for v in self.values])

    def evidence_quotes(self) -> list[str]:
        quotes = [v.evidence for v in self.values]
        if self.statement_evidence:
            quotes.append(self.statement_evidence)
        return quotes


# --- What the system keeps after checking the answers ---


class Evidence(BaseModel):
    quote: str
    page: int | None = None
    verified: bool = Field(
        default=False, description="The quote was found verbatim in the text the model was shown."
    )


class PropertyValue(BaseModel):
    quantity: Quantity
    value: float | None = None
    unit: str | None = None
    normalized_value: float | None = Field(
        default=None, description="value converted to the quantity's normalized unit."
    )
    material: str | None = None
    conditions: str | None = None
    evidence: Evidence


class Statement(BaseModel):
    text: str
    evidence: Evidence


class PropertyFinding(BaseModel):
    """The result for one Property in one Document."""

    doi: str
    property: Property
    reported: bool
    values: list[PropertyValue] = Field(default_factory=list)
    statement: Statement | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "PropertyFinding":
        if not self.reported and (self.values or self.statement):
            raise ValueError("a finding that is not reported must not carry values or a statement")
        _check_quantities(self.property, [v.quantity for v in self.values])
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verified(self) -> bool:
        """Every evidence quote was found in the source text."""
        evidences = [v.evidence for v in self.values]
        if self.statement:
            evidences.append(self.statement.evidence)
        return all(e.verified for e in evidences)


# --- Analysis Runs ---


def finding_key(
    doi: str,
    prop: Property,
    method: AnalysisMethod,
    rendition: Rendition,
    model: str,
    prompt_version: str,
    settings: str = "",
) -> str:
    """Identity of a stored Finding: the same inputs give the same answer (temperature 0),
    so an Analysis Run reuses a stored Finding with this key instead of asking again.
    `settings` holds the method's own inputs, e.g. top_k and embedding model for Retrieval."""
    raw = "|".join(
        [doi, prop.value, method.value, rendition.value, model, prompt_version, settings]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class StoredFinding(PropertyFinding):
    """A Property Finding with the inputs that produced it."""

    key: str
    file_name: str = Field(default="", description="PDF file name of the Document.")
    method: AnalysisMethod
    rendition: Rendition
    model: str
    prompt_version: str
    settings: str = ""
    pages_asked: int = Field(default=0, description="Model calls made for this Finding.")
    pages_failed: int = 0
    duration_s: float = 0.0
    created_at: str = ""


# Which Documents a run was asked to cover: the whole Corpus, the Ground Truth
# Documents, or a list of DOIs given by hand.
RunScope = Literal["corpus", "ground_truth", "custom"]


class AnalysisRunRequest(BaseModel):
    method: AnalysisMethod = AnalysisMethod.PROMPTED
    rendition: Rendition = Rendition.OCR
    model: str | None = Field(default=None, description="Chat model; empty = the default model.")
    properties: list[Property] = Field(default_factory=lambda: list(Property), min_length=1)
    dois: list[str] | None = Field(
        default=None,
        description=(
            "Documents to analyse; empty = every Document with this Rendition in the scope."
        ),
    )
    scope: RunScope | None = Field(
        default=None,
        description=(
            "corpus: every Document; ground_truth: the Ground Truth Documents; custom: the DOIs "
            "given. Empty = custom when DOIs are given, otherwise ground_truth."
        ),
    )
    overwrite: bool = Field(
        default=False, description="Ask the model again even when a matching Finding is stored."
    )


FindingStatus = Literal["analysed", "reused", "failed"]
RunState = Literal["running", "completed", "failed", "cancelled"]


class FindingOutcome(BaseModel):
    doi: str
    property: Property
    status: FindingStatus
    key: str | None = None
    reported: bool | None = None
    verified: bool | None = None
    error: str | None = None
    duration_s: float = 0.0


class AnalysisRun(BaseModel):
    id: str
    method: AnalysisMethod
    rendition: Rendition
    model: str
    settings: str = ""
    properties: list[Property]
    prompt_versions: dict[Property, str]
    dois: list[str]
    scope: RunScope | None = Field(
        default=None, description="None for runs recorded before scopes were stored."
    )
    state: RunState = "running"
    message: str = ""
    started_at: str
    finished_at: str | None = None
    outcomes: list[FindingOutcome] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.dois) * len(self.properties)

    def summary(self) -> dict[str, int]:
        counts = {"total": self.total, "analysed": 0, "reused": 0, "failed": 0}
        for outcome in self.outcomes:
            counts[outcome.status] += 1
        return counts
