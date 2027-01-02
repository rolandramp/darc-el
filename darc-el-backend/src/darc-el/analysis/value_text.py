"""Find a known value in a text, written with its unit.

The counterpart of `evidence.quote_in_text` for Ground Truth values, which have no quote. The
number must carry its unit, on its own or as part of a list ("310, 350 and 390 mV"), in any
unit of the Quantity ("0.31 V"). Tafel slopes and scan rates (mV dec⁻¹, mV s⁻¹) are not
overpotentials. What the value belongs to (material, conditions) is not checked.
"""

from __future__ import annotations

import math
import re
import unicodedata

from vocabulary import Quantity

from .units import normalize_value

_TAG = re.compile(r"<[^<>]+>")
_LATEX_COMMAND = re.compile(r"\\(?:[a-zA-Z]+|[^a-zA-Z])")
_LATEX_SYNTAX = re.compile(r"[\s$^_{}~]+")

_THOUSANDS = r"\d{1,3}(?:(?:,\d{3})+|(?: 000)+)(?!\d)(?:\.\d+)?"
_NUMBER = rf"(?:{_THOUSANDS}|\d+(?:\.\d+)?)"
_MARGIN = rf"\s*(?:±|\+/-)\s*{_NUMBER}"
_SEPARATOR = r"\s*(?:,\s*(?:and|or)\b|,|;|/|&|-|\band\b|\bor\b|\bto\b)\s*[≈∼<>]?\s*"
# Atomic, `(?>`: a list can be split up in many ways, and trying them all when no unit follows takes
# twice as long with each number. Only odd spellings lose a reading by it, such as "1,310 000 min".
# Known limit: without spaces, a margin takes the value after it: "310±5,350.5 h" gives no 350.5.
_LIST = rf"(?<![\d.])(?<!\d,)((?>{_NUMBER}(?:{_MARGIN})?(?:{_SEPARATOR}{_NUMBER}(?:{_MARGIN})?)*))"

# What follows a voltage that is a slope, a scan rate or another "per" quantity.
_PER = r"(?!\s*(?:/\s*[A-Za-z]|per\b|dec(?:ade)?\b|[sh]\s?-\s?1))"
_NOT_INVERSE = r"(?!\s?-\s?1)"
_ACTIVATION_ENERGY_UNIT = r"(?:kJ|kcal|J)\s?(?:/\s?mol\b|mol\s?-\s?1)|m?eV\b"
# How each unit `normalize_value` converts is written in a text.
_UNIT_PATTERNS: dict[Quantity, str] = {
    Quantity.OVERPOTENTIAL_MV: rf"\s?(mV|V)\b{_PER}",
    Quantity.ACTIVATION_ENERGY_KJ_MOL: rf"\s?({_ACTIVATION_ENERGY_UNIT})",
    Quantity.DURATION_H: (
        rf"[\s-]?(h|hrs?|hours?|mins?|minutes?|s|sec|seconds|d|days?)\b{_NOT_INVERSE}"
    ),
    Quantity.CYCLES: (
        r"(?:th|st|nd|rd)?[\s-]?(?:(?:CV|cyclic voltammetry|voltammetric|potential)\s)?(cycles?)\b"
    ),
    Quantity.PERFORMANCE_LOSS_PCT: r"\s?(%|percent\b)",
    Quantity.CATALYST_LOSS_PCT: r"\s?(%|percent\b)",
}
_PATTERNS = {q: re.compile(_LIST + unit) for q, unit in _UNIT_PATTERNS.items()}
_NUMBERS = re.compile(_NUMBER)
_MARGINS = re.compile(_MARGIN)


def _plain(text: str) -> str:
    """Without HTML tags and LaTeX markup, with one kind of minus sign and single spaces."""
    text = _TAG.sub(" ", text).replace(r"\pm", "±")
    text = unicodedata.normalize("NFKC", _LATEX_COMMAND.sub(" ", text))
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = re.sub(r"[·⋅∙•]", " ", text)
    return _LATEX_SYNTAX.sub(" ", text)


def _readings(number: str) -> list[float]:
    """ "5,000" is 5000; "310,350" may also be a list that lost its space."""
    parts = number.replace(" ", "").split(",")
    readings = [float("".join(parts))]
    if len(parts) > 1 and not any(part.startswith("0") for part in parts):
        readings.extend(float(part) for part in parts)
    return readings


class ValueFinder:
    """Looks for many values in one text, cleaning the text once."""

    def __init__(self, text: str) -> None:
        self._text = _plain(text)
        self._values: dict[Quantity, list[float]] = {}

    def contains(self, quantity: Quantity, value: float) -> bool:
        if quantity not in self._values:
            self._values[quantity] = self._written(quantity)
        return any(math.isclose(value, v, rel_tol=1e-6) for v in self._values[quantity])

    def _written(self, quantity: Quantity) -> list[float]:
        """Every value of the Quantity in the text, in its normalized unit."""
        found = []
        for match in _PATTERNS[quantity].finditer(self._text):
            for number in _NUMBERS.findall(_MARGINS.sub("", match.group(1))):
                for reading in _readings(number):
                    normalized = normalize_value(quantity, reading, match.group(2))
                    if normalized is not None:
                        found.append(normalized)
        return found


def value_in_text(quantity: Quantity, value: float, text: str) -> bool:
    return ValueFinder(text).contains(quantity, value)
