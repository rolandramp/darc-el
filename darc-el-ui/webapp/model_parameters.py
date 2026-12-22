"""Model Parameters on the forms: their bounds, how a form's value is read, and which values
a form sends as overrides (spec decisions 7, 8 and 14).

The Analysis page and the Text Extraction form prefill their parameter inputs from the
chosen model's registry values. Next to each input a hidden prefilled_<key> input holds the
value it was prefilled with, so the view sends only the values the user changed: an
unchanged value is left to the backend, which reads it from the registry itself.

A chat model's temperature, top_p, reasoning_effort, seed, presence_penalty and top_k may be
"not sent": a <key>_not_sent box next to the number, the blank option of the dropdown. Changed
to "not sent", such a value is sent as an explicit null.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

# The values the backend's ReasoningEffort allows; which of them a model accepts is left to the
# Provider (spec decision 5).
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# The inputs' labels and bounds, as in the backend's ChatParameters / OcrParameters.
# request_timeout and top_p must be more than 0, which HTML cannot say: parse_number refuses 0.
FIELDS = {
    "temperature": {"label": "Temperature", "min": "0", "max": "2", "step": "any"},
    "max_tokens": {"label": "Max tokens", "min": "1", "step": "1"},
    "top_p": {"label": "Top P", "min": "0", "max": "1", "step": "any"},
    "reasoning_effort": {"label": "Reasoning effort", "choices": REASONING_EFFORTS},
    "seed": {"label": "Seed", "min": "0", "step": "1"},
    "presence_penalty": {"label": "Presence penalty", "min": "-2", "max": "2", "step": "any"},
    "top_k": {"label": "Top K", "min": "1", "step": "1"},
    "request_timeout": {"label": "Request timeout (s)", "min": "0", "step": "any"},
}
# The whole numbers and their lowest value.
WHOLE_NUMBERS = {"max_tokens": 1, "seed": 0, "top_k": 1}
# What can be overridden; use_json_schema is set only in the registry.
CHAT_OVERRIDES = (
    "temperature",
    "max_tokens",
    "top_p",
    "reasoning_effort",
    "seed",
    "presence_penalty",
    "top_k",
)
OCR_OVERRIDES = ("temperature", "max_tokens", "request_timeout")
# The chat overrides that may be "not sent"; OCR's temperature stays a required number.
CHAT_NOT_SENT = (
    "temperature",
    "top_p",
    "reasoning_effort",
    "seed",
    "presence_penalty",
    "top_k",
)
PREFILLED = "prefilled_"
NOT_SENT = "_not_sent"
# A blank field: no override, unlike None, which is "not sent".
_BLANK = object()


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
    # The prefilled twin too, or two long seeds could compare equal as floats.
    lowest = WHOLE_NUMBERS.get(key.removeprefix(PREFILLED))
    if lowest is not None:
        exact = Decimal(text)  # a seed may have more digits than a float holds
        if exact != exact.to_integral_value() or exact < lowest:
            raise ValueError(f"{key} must be a whole number of at least {lowest}.")
        return int(exact)
    if key == "presence_penalty" and not -2 <= value <= 2:
        raise ValueError("presence_penalty must be from -2 to 2.")
    if key == "request_timeout" and value <= 0:
        raise ValueError("request_timeout must be more than 0 seconds.")
    if key == "top_p" and not 0 < value <= 1:
        raise ValueError("top_p must be more than 0 and at most 1.")
    return value


def parse_effort(post, key: str = "reasoning_effort") -> str | None:
    """The reasoning effort picked in the form; None for the "not sent" choice (blank).

    ValueError when it is not one of REASONING_EFFORTS.
    """
    text = str(post.get(key, "")).strip()
    if not text:
        return None
    if text not in REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, not {text!r}."
        )
    return text


def _has_not_sent_box(key: str, not_sent: tuple[str, ...]) -> bool:
    """Whether the key's input has a "not sent" box: a number that may be null."""
    return key in not_sent and "choices" not in FIELDS[key]


def input_values(
    parameters: dict[str, Any] | None, keys: tuple[str, ...], not_sent: tuple[str, ...] = ()
) -> dict[str, str | bool]:
    """The values as the inputs show them: numbers as text, so 0.0 is shown and not blank;
    a value the model does not declare is blank. A number of `not_sent` also has
    <key>_not_sent, true when the model's value is null; a dropdown's null is blank."""
    parameters = parameters or {}
    values: dict[str, str | bool] = {}
    for key in keys:
        value = parameters.get(key)
        values[key] = "" if value is None else str(value)
        if _has_not_sent_box(key, not_sent):
            values[key + NOT_SENT] = key in parameters and value is None
    return values


def override_fields(
    parameters: dict[str, Any] | None, keys: tuple[str, ...], not_sent: tuple[str, ...] = ()
) -> list[dict]:
    """The inputs of _parameter_overrides.html, prefilled with the model's values."""
    values = input_values(parameters, keys, not_sent)
    return [
        {
            "key": key,
            "value": values[key],
            "has_not_sent": _has_not_sent_box(key, not_sent),
            "not_sent": values.get(key + NOT_SENT, False),
            **FIELDS[key],
        }
        for key in keys
    ]


def _form_value(post, key: str, not_sent: tuple[str, ...], prefix: str = "") -> Any:
    """One parameter as the form gives it: a value, None for "not sent", or _BLANK.

    ValueError when it is not a number, out of bounds, not a known effort, or a number that is
    also ticked as not sent.
    """
    name = prefix + key
    if "choices" in FIELDS[key]:
        return parse_effort(post, name) if name in post else _BLANK
    # Bounds matter for what the user entered; overrides() ignores a prefilled twin that is refused.
    value = parse_number(post, name)
    if _has_not_sent_box(key, not_sent) and post.get(name + NOT_SENT):
        if value is not None:
            raise ValueError(
                f"{key} is both set to {value} and ticked as not sent: clear one of them."
            )
        return None
    return _BLANK if value is None else value


def overrides(post, keys: tuple[str, ...], not_sent: tuple[str, ...] = ()) -> dict[str, Any]:
    """The values the user changed from the prefilled ones; a blank one is not sent, one
    changed to "not sent" is sent as None.

    ValueError when a changed value is not a number or out of bounds.
    """
    changed: dict[str, Any] = {}
    for key in keys:
        value = _form_value(post, key, not_sent)
        if value is _BLANK:
            continue
        try:
            prefilled = _form_value(post, key, not_sent, PREFILLED)
        except ValueError:
            prefilled = _BLANK
        if prefilled is _BLANK or value != prefilled:
            changed[key] = value
    return changed


def parameter_cells(row: dict[str, Any]) -> dict[str, str]:
    """A run's or Benchmark row's Model Parameters as table cells: `?` when not recorded (a
    run stored before them, max_tokens null), `–` when not sent. use_json_schema is no override
    and never "not sent": on, off, or `?` when the run did not record it."""
    recorded = row.get("max_tokens") is not None
    cells = {}
    for key in CHAT_OVERRIDES:
        value = row.get(key)
        cells[key] = "?" if not recorded else "–" if value is None else str(value)
    use_json_schema = row.get("use_json_schema")
    cells["use_json_schema"] = (
        "?" if use_json_schema is None else "on" if use_json_schema else "off"
    )
    return cells
