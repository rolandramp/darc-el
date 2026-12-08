"""Convert reported values into each Quantity's normalized unit."""

from __future__ import annotations

import re
import unicodedata

from core.property_analysis import Quantity

_EV_TO_KJ_MOL = 96.485

# Normalized unit spelling -> factor into the Quantity's unit.
_FACTORS: dict[Quantity, dict[str, float]] = {
    Quantity.OVERPOTENTIAL_MV: {"mv": 1.0, "v": 1000.0},
    Quantity.ACTIVATION_ENERGY_KJ_MOL: {
        "kj/mol": 1.0,
        "j/mol": 0.001,
        "kcal/mol": 4.184,
        "ev": _EV_TO_KJ_MOL,
        "mev": _EV_TO_KJ_MOL / 1000,
    },
    Quantity.DURATION_H: {
        "h": 1.0,
        "hr": 1.0,
        "hrs": 1.0,
        "hour": 1.0,
        "hours": 1.0,
        "min": 1 / 60,
        "mins": 1 / 60,
        "minute": 1 / 60,
        "minutes": 1 / 60,
        "s": 1 / 3600,
        "sec": 1 / 3600,
        "seconds": 1 / 3600,
        "d": 24.0,
        "day": 24.0,
        "days": 24.0,
    },
    Quantity.CYCLES: {"": 1.0, "cycle": 1.0, "cycles": 1.0, "cv": 1.0, "cvcycles": 1.0},
    Quantity.PERFORMANCE_LOSS_PCT: {"": 1.0, "%": 1.0, "percent": 1.0},
    Quantity.CATALYST_LOSS_PCT: {"": 1.0, "%": 1.0, "percent": 1.0},
}

# Quantities that are unitless counts or percentages: a missing unit is fine.
_UNIT_OPTIONAL = {Quantity.CYCLES, Quantity.PERFORMANCE_LOSS_PCT, Quantity.CATALYST_LOSS_PCT}


def normalize_unit(unit: str | None) -> str:
    if not unit:
        return ""
    text = unicodedata.normalize("NFKC", unit).casefold()
    text = text.replace("−", "-").replace("·", " ").replace("⋅", " ")
    text = re.sub(r"[\s$^{}]", "", text)
    text = re.sub(r"mol-1$", "/mol", text)  # kJ mol-1 -> kJ/mol
    return text


def normalize_value(quantity: Quantity, value: float | None, unit: str | None) -> float | None:
    """The value in the Quantity's unit, or None when the unit is unknown."""
    if value is None:
        return None
    key = normalize_unit(unit)
    if not key and quantity not in _UNIT_OPTIONAL:
        return None
    factor = _FACTORS[quantity].get(key)
    if factor is None:
        return None
    return value * factor
