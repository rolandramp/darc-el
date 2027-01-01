"""Ask the chat model about one Property in one piece of text (shared by both Analysis Methods)."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any

from infra import tracing
from infra.completion_text import extract_completion_text, extract_finish_reason
from infra.llm import ReasoningEffort, is_answer_timeout
from pydantic import ValidationError
from vocabulary import PROPERTY_QUANTITIES, Property

from .models import (
    ECONOMIC_ASSESSMENTS,
    NO_ASSESSMENT,
    RECORDED_PARAMETERS,
    PropertyAnswer,
)
from .prompt_sets import PromptSet

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_NULLABLE_STRING = {"type": ["string", "null"]}
# How much bigger the token budget gets after an answer was cut off before it began.
LENGTH_RETRY_FACTOR = 4
# Seconds to wait for a connection, however long the answer may take (the OpenAI client's default).
CONNECT_TIMEOUT_S = 5.0
# How often a call is repeated after a 429, a 5xx or a connection error. The delay doubles from
# the first one, unless the provider names its own in Retry-After, which is followed up to a cap.
TRANSIENT_RETRIES = 2
FIRST_RETRY_DELAY_S = 1.0
MAX_RETRY_AFTER_S = 60.0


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


class _TracedCalls:
    """The calls of one `ask` as its Trace shows them: named after the Property, with the page (if
    the text is one page) and a number that counts every call, whatever it repeats."""

    def __init__(self, prop: Property, page: int | None) -> None:
        self._name = prop.value
        self._page = {} if page is None else {"page": page}
        self._attempt = 0

    def next_labels(self, sent_parameters: dict[str, Any]) -> dict[str, Any]:
        """Count one more call; the extra arguments that label it in the Trace."""
        self._attempt += 1
        return tracing.call_labels(
            self._name,
            {**self._page, "attempt": self._attempt, "sent_parameters": sent_parameters},
        )

    def mark_unusable(self, reason: str, finish_reason: str | None) -> None:
        """Say that the last call's answer could not be used. It takes an event of its own: the
        call is closed, as a success, before its answer is read."""
        tracing.trace_warning(
            "unusable-answer",
            reason,
            {**self._page, "attempt": self._attempt, "finish_reason": finish_reason},
        )


class PropertyAsker:
    """Sends one Prompt Set + one text to an OpenAI-compatible chat client.

    The keyword arguments up to `request_timeout` are the model's Model Parameters, from the
    registry or a run's overrides; they have no defaults here. A `temperature`, `top_p`,
    `reasoning_effort`, `seed`, `presence_penalty` or `top_k` of None is not sent, so the
    provider's default applies. `request_timeout` is the seconds to wait for one answer.

    `retries` is how often it asks again after an unusable answer. Repeating a call after a
    transient error (TRANSIENT_RETRIES) is separate, and the only repeating there should be: give
    it a client whose own retries are off. `sleep` waits between those calls.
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
        seed: int | None,
        presence_penalty: float | None,
        top_k: int | None,
        request_timeout: float,
        retries: int = 1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_schema = use_json_schema
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.presence_penalty = presence_penalty
        self.top_k = top_k
        self.request_timeout = request_timeout
        self.retries = retries
        self._sleep = sleep

    def recorded_parameters(self) -> dict[str, Any]:
        """The effective Model Parameters, as an Analysis Run and its Findings record them."""
        return {name: getattr(self, name) for name in RECORDED_PARAMETERS}

    def with_overrides(
        self,
        temperature: float | None | _NotGiven = NOT_GIVEN,
        max_tokens: int | None = None,
        top_p: float | None | _NotGiven = NOT_GIVEN,
        reasoning_effort: ReasoningEffort | None | _NotGiven = NOT_GIVEN,
        seed: int | None | _NotGiven = NOT_GIVEN,
        presence_penalty: float | None | _NotGiven = NOT_GIVEN,
        top_k: int | None | _NotGiven = NOT_GIVEN,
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
            seed=self.seed if seed is NOT_GIVEN else seed,
            presence_penalty=(
                self.presence_penalty if presence_penalty is NOT_GIVEN else presence_penalty
            ),
            top_k=self.top_k if top_k is NOT_GIVEN else top_k,
            request_timeout=self.request_timeout,
            retries=self.retries,
            sleep=self._sleep,
        )

    def ask(self, prompt_set: PromptSet, text: str, page: int | None = None) -> PropertyAnswer:
        """The model's answer; AskError when no call gave a usable one. `page` is where the text
        comes from, when that is one page: only the Trace shows it."""
        calls = _TracedCalls(prompt_set.property, page)
        messages = build_messages(prompt_set, text)
        max_tokens = self.max_tokens
        last_error = ""
        for _ in range(self.retries + 1):
            raw, finish_reason = self._complete(prompt_set.property, messages, max_tokens, calls)
            if not raw.strip():
                # Never echo an empty answer back: some providers (Mistral) reject an
                # assistant message without content. A reasoning model that spent the
                # whole budget thinking gets a bigger budget instead.
                if finish_reason == "length":
                    last_error = f"the model used all {max_tokens} tokens without answering"
                    max_tokens *= LENGTH_RETRY_FACTOR
                else:
                    last_error = "the model gave an empty answer"
            else:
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
            calls.mark_unusable(last_error, finish_reason)
        raise AskError(last_error)

    def _complete(
        self,
        prop: Property,
        messages: list[dict[str, str]],
        max_tokens: int,
        calls: _TracedCalls,
    ) -> tuple[str, str | None]:
        from openai import Timeout  # type: ignore[import-not-found]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            # A plain number would be the connect timeout too.
            "timeout": Timeout(
                self.request_timeout, connect=min(CONNECT_TIMEOUT_S, self.request_timeout)
            ),
        }
        # A None parameter is not sent: the provider's default applies.
        nullable_parameters = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "reasoning_effort": self.reasoning_effort,
            "seed": self.seed,
            "presence_penalty": self.presence_penalty,
        }
        payload.update(
            {key: value for key, value in nullable_parameters.items() if value is not None}
        )
        if self.top_k is not None:
            # Not an OpenAI parameter: the client takes it only as an extra field of the body.
            payload["extra_body"] = {"top_k": self.top_k}
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{prop.value}_answer",
                    "schema": answer_schema(prop),
                    "strict": True,
                },
            }
        # Read from the request itself, so the Trace shows what was sent and nothing else.
        sent = {**payload, **payload.get("extra_body", {})}
        sent_parameters = {name: sent[name] for name in RECORDED_PARAMETERS if name in sent}
        for repeat in range(TRANSIENT_RETRIES + 1):
            labels = calls.next_labels(sent_parameters)
            try:
                completion = self.client.chat.completions.create(**payload, **labels)
                break
            except Exception as exc:
                # Strata answers a JSON-schema request that ran out of tokens with an error
                # (a 502) instead of a cut-off completion: treat it as one, so the answer
                # gets a bigger budget rather than failing the whole Analysis Run.
                if "finish_reason=length" in str(exc):
                    return "", "length"
                # Asking again would likely wait as long again: it fails the page.
                if is_answer_timeout(exc):
                    raise AskError(
                        f"the model did not answer within {self.request_timeout:g} s"
                    ) from exc
                if _is_transient(exc) and repeat < TRANSIENT_RETRIES:
                    delay = _retry_after(exc) or FIRST_RETRY_DELAY_S * 2**repeat
                    self._sleep(delay)
                    continue
                # A 400 is about this request (its text, its length), not the model being
                # unreachable: it fails the page, not the whole Analysis Run.
                if getattr(exc, "status_code", None) == 400:
                    message = _provider_message(exc)
                    raise AskError(f"the provider rejected the request: {message}") from exc
                raise
        return extract_completion_text(completion), extract_finish_reason(completion)


def _is_transient(exc: Exception) -> bool:
    """A 429, a 5xx or a failure to connect. An answer timeout is a connection error to the
    client as well: rule it out first."""
    from openai import APIConnectionError  # type: ignore[import-not-found]

    status = getattr(exc, "status_code", None)
    return isinstance(exc, APIConnectionError) or (
        isinstance(status, int) and (status == 429 or 500 <= status < 600)
    )


def _retry_after(exc: Exception) -> float | None:
    """The seconds of the response's Retry-After header (a number or an HTTP date), at most
    MAX_RETRY_AFTER_S; None without a usable one."""
    header = getattr(getattr(exc, "response", None), "headers", {}).get("retry-after")
    if not header:
        return None
    try:
        seconds = float(header)
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
        except ValueError:
            return None
        if date.tzinfo is None:  # "-0000": UTC, by RFC 5322
            date = date.replace(tzinfo=timezone.utc)
        seconds = (date - datetime.now(timezone.utc)).total_seconds()
    if math.isnan(seconds) or seconds <= 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_S)


def _provider_message(exc: Exception) -> str:
    """The upstream provider's own message when the gateway (OpenRouter) passes it on."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        raw = (body.get("metadata") or {}).get("raw")
        if isinstance(raw, str):
            try:
                message = json.loads(raw).get("message")
            except json.JSONDecodeError, AttributeError:
                message = raw
            if message:
                return str(message)
        if body.get("message"):
            return str(body["message"])
    return str(exc)
