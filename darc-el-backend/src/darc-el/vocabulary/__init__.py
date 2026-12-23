"""The shared domain enums every slice may use, and which Quantities belong to each Property. Terms follow GLOSSARY.md at the repo root.

This package imports nothing from the project, so any slice can depend on it without
depending on another slice.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["PROPERTY_QUANTITIES", "AnalysisMethod", "Property", "Quantity", "Rendition"]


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
    # Never holds Figure Values; OCR_FIGURES is that text with them added.
    OCR = "ocr"
    OCR_FIGURES = "ocr_figures"


class Quantity(str, Enum):
    """A measurable value that is reported for a Property, in its normalized unit."""

    OVERPOTENTIAL_MV = "overpotential_mV"
    ACTIVATION_ENERGY_KJ_MOL = "activation_energy_kJ_mol"
    DURATION_H = "duration_h"
    CYCLES = "cycles"
    PERFORMANCE_LOSS_PCT = "performance_loss_pct"
    CATALYST_LOSS_PCT = "catalyst_loss_pct"


# Which Quantities are reported for each Property.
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
