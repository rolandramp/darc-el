"""Ask the chat model about one Property in one piece of text (shared by both Analysis Methods)."""

from __future__ import annotations

import json
import re
from typing import Any

from core.property_analysis import (
    ECONOMIC_ASSESSMENTS,
    NO_ASSESSMENT,
    PROPERTY_QUANTITIES,
    PropertyAnswer,
)
from infra.completion_text import extract_completion_text
from pydantic import ValidationError
from service.prompt_set_service import PromptSet
from vocabulary import Property

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_NULLABLE_STRING = {"type": ["string", "null"]}


class AskError(RuntimeError):
    """The model gave no usable answer, even after a retry."""


def answer_schema(prop: Property) -> dict[str, Any]:
    """JSON schema of a PropertyAnswer, narrowed to the Property's own quantities.

    Evidence comes first in each value, so the model quotes before it reads a number off,
    and `reported` comes last, so it is decided after the evidence is written down.
    """
    quantities = PROPERTY_QUANTITIES[prop]
    properties: dict[str, Any] = {}
    if quantities:
        properties["values"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence": {"type": "string"},
                    "quantity": {"type": "string", "enum": [q.value for q in quantities]},
                    "value": {"type": ["number", "null"]},
                    "unit": _NULLABLE_STRING,
                    "material": _NULLABLE_STRING,
                    "conditions": _NULLABLE_STRING,
                },
                "required": ["evidence", "quantity", "value", "unit", "material", "conditions"],
                "additionalProperties": False,
            },
        }
    else:
        properties["statement_evidence"] = _NULLABLE_STRING
        properties["statement"] = _NULLABLE_STRING
        properties["assessment"] = {"type": "string", "enum": list(ECONOMIC_ASSESSMENTS)}
    properties["reported"] = {"type": "boolean"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _example_json(answer: PropertyAnswer, prop: Property) -> str:
    data: dict[str, Any] = {}
    if PROPERTY_QUANTITIES[prop]:
        data["values"] = [
            {
                "evidence": v.evidence,
                "quantity": v.quantity.value,
                "value": v.value,
                "unit": v.unit,
                "material": v.material,
                "conditions": v.conditions,
            }
            for v in answer.values
        ]
    else:
        data["statement_evidence"] = answer.statement_evidence
        data["statement"] = answer.statement
        data["assessment"] = answer.assessment or NO_ASSESSMENT
    data["reported"] = answer.reported
    return json.dumps(data, ensure_ascii=False)


def _passage(text: str) -> str:
    return f"Passage:\n<<<\n{text}\n>>>\nAnswer with JSON only."


def build_messages(prompt_set: PromptSet, text: str) -> list[dict[str, str]]:
    schema = json.dumps(answer_schema(prompt_set.property), ensure_ascii=False)
    messages = [
        {
            "role": "system",
            "content": f"{prompt_set.instructions}\n\nAnswer with one JSON object matching this schema:\n{schema}",
        }
    ]
    for example in prompt_set.examples:
        messages.append({"role": "user", "content": _passage(example.text)})
        messages.append(
            {"role": "assistant", "content": _example_json(example.answer, prompt_set.property)}
        )
    messages.append({"role": "user", "content": _passage(text)})
    return messages


def parse_answer(raw: str, prop: Property) -> PropertyAnswer:
    """Parse and validate a model answer; raises ValueError when it isn't usable."""
    text = _FENCE.sub("", raw.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"answer is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")
    if data.get("assessment") == NO_ASSESSMENT:
        # The classification wins over a statement: "none" means not reported.
        data.update(reported=False, statement=None, statement_evidence=None)
    # Small models often say reported=false and still list what they found:
    # the content wins over the flag.
    if data.get("values") or data.get("statement"):
        data["reported"] = True
    if not data.get("statement"):
        data["statement"] = None
        data["statement_evidence"] = None
    try:
        answer = PropertyAnswer.model_validate(data)
        answer.check_for(prop)
    except (ValidationError, ValueError) as exc:
        raise ValueError(f"answer does not fit the schema: {exc}") from exc
    return answer


class PropertyAsker:
    """Sends one Prompt Set + one text to an OpenAI-compatible chat client."""

    def __init__(
        self,
        client: Any,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        use_json_schema: bool = True,
        retries: int = 1,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_schema = use_json_schema
        self.retries = retries

    def ask(self, prompt_set: PromptSet, text: str) -> PropertyAnswer:
        messages = build_messages(prompt_set, text)
        last_error = ""
        for _ in range(self.retries + 1):
            raw = self._complete(prompt_set.property, messages)
            try:
                return parse_answer(raw, prompt_set.property)
            except ValueError as exc:
                last_error = str(exc)
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"That answer was not usable ({last_error}). "
                        "Answer again with one JSON object matching the schema.",
                    },
                ]
        raise AskError(last_error)

    def _complete(self, prop: Property, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{prop.value}_answer",
                    "schema": answer_schema(prop),
                    "strict": True,
                },
            }
        completion = self.client.chat.completions.create(**payload)
        return extract_completion_text(completion)
