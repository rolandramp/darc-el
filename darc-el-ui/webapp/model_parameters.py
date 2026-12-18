"""Model Parameters on the forms: their bounds, how a form's value is read, and which values
a form sends as overrides (spec decisions 7, 8 and 14).

The Analysis page and the Text Extraction form prefill their parameter inputs from the
chosen model's registry values. Next to each input a hidden prefilled_<key> input holds the
value it was prefilled with, so the view sends only the values the user changed: an
unchanged value is left to the backend, which reads it from the registry itself.
"""

from __future__ import annotations

import math
from typing import Any

# The inputs' labels and bounds, as in the backend's ChatParameters / OcrParameters.
# request_timeout must be more than 0, which HTML cannot say: parse_number refuses 0.
FIELDS = {
    "temperature": {"label": "Temperature", "min": "0", "max": "2", "step": "any"},
    "max_tokens": {"label": "Max tokens", "min": "1", "step": "1"},
    "request_timeout": {"label": "Request timeout (s)", "min": "0", "step": "any"},
}
# What can be overridden; use_json_schema is set only in the registry.
CHAT_OVERRIDES = ("temperature", "max_tokens")
OCR_OVERRIDES = ("temperature", "max_tokens", "request_timeout")
PREFILLED = "prefilled_"
# The values the backend's ReasoningEffort allows; which of them a model accepts is left to the
# Provider (spec decision 5).
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def parse_number(post, key: str) -> float | int | None:
    """One numeric Model Parameter from the form, None when left blank.

    ValueError, saying why, when it is not a number or out of bounds.
    """
    text = str(post.get(key, "")).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{key} must be a number, not {text!r}.") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a number, not {text!r}.")
    if key == "temperature" and not 0 <= value <= 2:
        raise ValueError("temperature must be from 0 to 2.")
    if key == "max_tokens":
        if not value.is_integer() or value < 1:
            raise ValueError("max_tokens must be a whole number of at least 1.")
        return int(value)
    if key == "request_timeout" and value <= 0:
        raise ValueError("request_timeout must be more than 0 seconds.")
    if key == "top_p" and not 0 < value <= 1:
        raise ValueError("top_p must be more than 0 and at most 1.")
    return value


def parse_effort(post) -> str | None:
    """The reasoning effort picked in the form; None for the "not sent" choice (blank).

    ValueError when it is not one of REASONING_EFFORTS.
    """
    text = str(post.get("reasoning_effort", "")).strip()
    if not text:
        return None
    if text not in REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, not {text!r}."
        )
    return text


def input_values(parameters: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, str]:
    """The values as the inputs show them: numbers as text, so 0.0 is shown and not blank;
    a value the model does not declare is blank."""
    parameters = parameters or {}
    return {key: "" if parameters.get(key) is None else str(parameters[key]) for key in keys}


def override_fields(parameters: dict[str, Any] | None, keys: tuple[str, ...]) -> list[dict]:
    """The inputs of _parameter_overrides.html, prefilled with the model's values."""
    values = input_values(parameters, keys)
    return [{"key": key, "value": values[key], **FIELDS[key]} for key in keys]


def overrides(post, keys: tuple[str, ...]) -> dict[str, float | int]:
    """The values the user changed from the prefilled ones; a blank one is not sent.

    ValueError when a changed value is not a number or out of bounds.
    """
    changed: dict[str, float | int] = {}
    for key in keys:
        value = parse_number(post, key)
        if value is None:
            continue
        try:
            prefilled = parse_number(post, PREFILLED + key)
        except ValueError:
            prefilled = None
        if value != prefilled:
            changed[key] = value
    return changed
