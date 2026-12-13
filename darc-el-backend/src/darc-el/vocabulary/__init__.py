"""The shared domain enums every slice may use. Terms follow GLOSSARY.md at the repo root.

This package imports nothing from the project, so any slice can depend on it without
depending on another slice (docs/adr/0003).
"""

from __future__ import annotations

from enum import Enum

__all__ = ["AnalysisMethod", "Property", "Quantity", "Rendition"]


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
