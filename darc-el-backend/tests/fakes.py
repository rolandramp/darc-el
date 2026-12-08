"""Test doubles shared by the Property Analysis tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any


class FakeChatClient:
    """OpenAI-compatible client whose replies come from `reply(messages, call_number)`."""

    def __init__(self, reply: Callable[[list[dict[str, str]], int], Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **payload: Any) -> dict[str, Any]:
        self.calls.append(payload)
        content = self._reply(payload["messages"], len(self.calls))
        if not isinstance(content, str):
            content = json.dumps(content)
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def last_passage(messages: list[dict[str, str]]) -> str:
    return messages[-1]["content"]


def markdown(pages: dict[int, str], stem: str = "10.1000_x") -> str:
    parts = ["---", f'source: "{stem}.pdf"', 'method: "ocr"', "---", "", f"# {stem}", ""]
    for number, text in pages.items():
        parts.extend([f"## Page {number}", "", text, ""])
    return "\n".join(parts)
