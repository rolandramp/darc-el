"""The Ground Truth: what people recorded by hand about each Document (GLOSSARY.md).

It knows nothing about where it came from. Consumers ask `GroundTruth`; how it keeps the
Documents is its own business.
"""

from __future__ import annotations

from infra.doi import normalize_doi
from pydantic import BaseModel, Field
from vocabulary import PROPERTY_QUANTITIES, Property, Quantity


class MaterialRow(BaseModel):
    """What was recorded about one material of a Document."""

    material: str | None = None
    values: dict[Quantity, float] = Field(default_factory=dict)
    unparsed: dict[Quantity, str] = Field(
        default_factory=dict,
        description="Entries that are not a number: reported, but no comparable value.",
    )
    economic_viability: str | None = None

    def reports(self, quantity: Quantity) -> bool:
        return quantity in self.values or quantity in self.unparsed


class ExpectedFinding(BaseModel):
    """What the Ground Truth says about one Property in one Document."""

    doi: str
    property: Property
    known: bool = Field(
        description="False when the Property was not assessed for the Document, so nothing is "
        "known about it."
    )
    reported: bool | None = None
    values: dict[Quantity, list[float]] = Field(default_factory=dict)


class DocumentGroundTruth(BaseModel):
    """The Ground Truth of one Document."""

    covered_properties: set[Property] = Field(
        description="The Properties assessed for the Document: only for these does a missing "
        "value mean that the Document does not report it."
    )
    materials: list[MaterialRow] = Field(default_factory=list)


class GroundTruth(BaseModel):
    source: str = Field(description="Where it came from, as a label for reports.")
    documents: dict[str, DocumentGroundTruth] = Field(description="By normalized DOI.")

    def __contains__(self, doi: str) -> bool:
        """False also for text that is no DOI."""
        try:
            return normalize_doi(doi) in self.documents
        except ValueError:
            return False

    def dois(self) -> list[str]:
        return list(self.documents)

    def materials(self, doi: str) -> list[MaterialRow]:
        return self.documents[normalize_doi(doi)].materials

    def expected(self, doi: str, prop: Property) -> ExpectedFinding:
        doi = normalize_doi(doi)
        document = self.documents[doi]
        if prop not in document.covered_properties:
            return ExpectedFinding(doi=doi, property=prop, known=False)
        if prop is Property.ECONOMIC_VIABILITY:
            reported = any(row.economic_viability for row in document.materials)
            return ExpectedFinding(doi=doi, property=prop, known=True, reported=reported)
        values: dict[Quantity, list[float]] = {}
        reported = False
        for quantity in PROPERTY_QUANTITIES[prop]:
            for row in document.materials:
                if row.reports(quantity):
                    reported = True
                if quantity in row.values:
                    values.setdefault(quantity, []).append(row.values[quantity])
        return ExpectedFinding(doi=doi, property=prop, known=True, reported=reported, values=values)

    def missing_from(self, available_dois: set[str]) -> list[str]:
        """Ground Truth Documents that have no counterpart in `available_dois`."""
        available = {normalize_doi(d) for d in available_dois}
        return [doi for doi in self.documents if doi not in available]
