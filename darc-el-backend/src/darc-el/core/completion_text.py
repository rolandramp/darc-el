"""Extract assistant text from an OpenAI-compatible completion payload.

Shared by the text prompt endpoint and the OCR endpoint so both tolerate the
dict and object shapes returned by different OpenAI-compatible providers.
"""

from __future__ import annotations

from typing import Any


def extract_completion_text(completion: Any) -> str:
    choices = (
        completion.get("choices")
        if isinstance(completion, dict)
        else getattr(completion, "choices", None)
    )
    if not choices:
        output_text = (
            completion.get("output_text")
            if isinstance(completion, dict)
            else getattr(completion, "output_text", None)
        )
        return str(output_text or "")

    first_choice = choices[0]
    if isinstance(first_choice, dict):
        message = first_choice.get("message")
        text = first_choice.get("text")
    else:
        message = getattr(first_choice, "message", None)
        text = getattr(first_choice, "text", None)

    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_text = item.get("text")
                if isinstance(item_text, str):
                    text_parts.append(item_text)
            else:
                item_text = getattr(item, "text", None)
                if isinstance(item_text, str):
                    text_parts.append(item_text)
        if text_parts:
            return "\n".join(text_parts)

    if isinstance(text, str):
        return text
    return ""


def extract_finish_reason(completion: Any) -> str | None:
    choices = (
        completion.get("choices")
        if isinstance(completion, dict)
        else getattr(completion, "choices", None)
    )
    if not choices:
        return None

    first_choice = choices[0]
    if isinstance(first_choice, dict):
        reason = first_choice.get("finish_reason")
    else:
        reason = getattr(first_choice, "finish_reason", None)
    return str(reason) if reason is not None else None
