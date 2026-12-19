"""Ask the chat model about one Property in one piece of text (shared by both Analysis Methods)."""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

from infra.completion_text import extract_completion_text, extract_finish_reason
from infra.llm import ReasoningEffort
from pydantic import ValidationError
from vocabulary import PROPERTY_QUANTITIES, Property

from .models import ECONOMIC_ASSESSMENTS, NO_ASSESSMENT, PropertyAnswer
from .prompt_sets import PromptSet

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_NULLABLE_STRING = {"type": ["string", "null"]}
# How much bigger the token budget gets after an answer was cut off before it began.
LENGTH_RETRY_FACTOR = 4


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


class _NotGiven(Enum):
    """The default of an override that was not given, as distinct from None ("not sent")."""

    NOT_GIVEN = "not given"


NOT_GIVEN = _NotGiven.NOT_GIVEN


class PropertyAsker:
    """Sends one Prompt Set + one text to an OpenAI-compatible chat client.

    `temperature`, `max_tokens`, `use_json_schema`, `top_p` and `reasoning_effort` are the
    model's Model Parameters, from the registry or a run's overrides; they have no defaults here
    (ADR 0006). A `temperature`, `top_p` or `reasoning_effort` of None is not sent, so the
    provider's default applies (ADR 0007).
    """

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        temperature: float | None,
        max_tokens: int,
        use_json_schema: bool,
        top_p: float | None,
        reasoning_effort: ReasoningEffort | None,
        retries: int = 1,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_schema = use_json_schema
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.retries = retries

    def with_overrides(
        self,
        temperature: float | None | _NotGiven = NOT_GIVEN,
        max_tokens: int | None = None,
        top_p: float | None | _NotGiven = NOT_GIVEN,
        reasoning_effort: ReasoningEffort | None | _NotGiven = NOT_GIVEN,
    ) -> "PropertyAsker":
        """A new asker with the run's overrides; a value not given keeps this asker's. For the
        nullable parameters None is an override to "not sent"; `max_tokens=None` is no override."""
        return PropertyAsker(
            self.client,
            self.model,
            temperature=self.temperature if temperature is NOT_GIVEN else temperature,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            use_json_schema=self.use_json_schema,
            top_p=self.top_p if top_p is NOT_GIVEN else top_p,
            reasoning_effort=(
                self.reasoning_effort if reasoning_effort is NOT_GIVEN else reasoning_effort
            ),
            retries=self.retries,
        )

    def ask(self, prompt_set: PromptSet, text: str) -> PropertyAnswer:
        messages = build_messages(prompt_set, text)
        max_tokens = self.max_tokens
        last_error = ""
        for _ in range(self.retries + 1):
            raw, finish_reason = self._complete(prompt_set.property, messages, max_tokens)
            if not raw.strip():
                # Never echo an empty answer back: some providers (Mistral) reject an
                # assistant message without content. A reasoning model that spent the
                # whole budget thinking gets a bigger budget instead.
                if finish_reason == "length":
                    last_error = f"the model used all {max_tokens} tokens without answering"
                    max_tokens *= LENGTH_RETRY_FACTOR
                else:
                    last_error = "the model gave an empty answer"
                continue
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

    def _complete(
        self, prop: Property, messages: list[dict[str, str]], max_tokens: int
    ) -> tuple[str, str | None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # A None parameter is not sent: the provider's default applies.
        nullable_parameters = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "reasoning_effort": self.reasoning_effort,
        }
        payload.update({key: value for key, value in nullable_parameters.items() if value is not None})
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{prop.value}_answer",
                    "schema": answer_schema(prop),
                    "strict": True,
                },
            }
        try:
            completion = self.client.chat.completions.create(**payload)
        except Exception as exc:
            # Strata answers a JSON-schema request that ran out of tokens with an error
            # (a 502) instead of a cut-off completion: treat it as one, so the answer
            # gets a bigger budget rather than failing the whole Analysis Run.
            if "finish_reason=length" in str(exc):
                return "", "length"
            # A 400 is about this request (its text, its length), not the model being
            # unreachable: it fails the page, not the whole Analysis Run.
            if getattr(exc, "status_code", None) == 400:
                message = _provider_message(exc)
                raise AskError(f"the provider rejected the request: {message}") from exc
            raise
        return extract_completion_text(completion), extract_finish_reason(completion)


def _provider_message(exc: Exception) -> str:
    """The upstream provider's own message when the gateway (OpenRouter) passes it on."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        raw = (body.get("metadata") or {}).get("raw")
        if isinstance(raw, str):
            try:
                message = json.loads(raw).get("message")
            except (json.JSONDecodeError, AttributeError):
                message = raw
            if message:
                return str(message)
        if body.get("message"):
            return str(body["message"])
    return str(exc)
