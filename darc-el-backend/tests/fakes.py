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


class FakeModels:
    """The Workspace's models: a fixed chat client, and optionally an embedder and an OCR service."""

    def __init__(
        self,
        client: Any,
        embedder: Any | None = None,
        ocr: Any | None = None,
        default_model: str = "m",
    ) -> None:
        self.client = client
        self._embedder = embedder
        self._ocr = ocr
        self.default_model = default_model

    def asker(self, model: str | None) -> Any:
        from service.property_asker import PropertyAsker

        return PropertyAsker(self.client, model or self.default_model, retries=0)

    def embedder(self) -> Any:
        if self._embedder is None:
            raise ValueError("No embedding model configured")
        return self._embedder

    def ocr(self) -> Any:
        if self._ocr is None:
            raise ValueError("No OCR model configured")
        return self._ocr


class BrokenStorage:
    """Storage whose stores cannot be set up, like Neo4j being down."""

    def analysis_store(self, doi_overrides: Any) -> Any:
        raise RuntimeError("neo4j down")

    def chunk_store(self, doi_overrides: Any) -> Any:
        raise RuntimeError("neo4j down")


def prompts_with_few_shot(dest: Any, doi: str) -> Any:
    """A copy of config/prompts/ in `dest` whose first few-shot example comes from `doi`."""
    import re
    import shutil

    from tests.paths import REPO_ROOT

    shutil.copytree(REPO_ROOT / "config" / "prompts", dest)
    path = dest / "activation_energy.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(re.sub(r"source_doi: \S+", f"source_doi: {doi}", text, count=1), "utf-8")
    return dest


def cli_workspace(**changes: Any) -> Any:
    """Patch the CLI's Workspace: built from the arguments as usual, then with `changes`."""
    from unittest.mock import patch

    import analyze_cli

    real = analyze_cli.workspace_from_args
    return patch.object(
        analyze_cli, "workspace_from_args", lambda args: real(args).replace(**changes)
    )
