from __future__ import annotations

from corpus.routes import default_upload_status
from fastapi import FastAPI
from infra.background_operations import BackgroundOperations
from infra.llm import LLMRegistryFileConfig, OpenAIClientService
from text_extraction.routes import start_text_extraction
from workspace import Workspace

__all__ = [
    "initialize_app_state",
]


def initialize_app_state(app: FastAPI, registry_config: LLMRegistryFileConfig) -> None:
    app.state.upload_status = default_upload_status()
    app.state.operations = BackgroundOperations()
    # An upload may start Text Extraction; the Corpus routes can't import that slice.
    app.state.start_text_extraction = start_text_extraction
    app.state.llm_client_service = OpenAIClientService(registry_config=registry_config)
    # Each request builds its own Workspace from the environment; tests replace this factory.
    app.state.workspace = lambda: Workspace.from_env(app.state.llm_client_service)
