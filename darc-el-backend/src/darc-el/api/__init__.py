from __future__ import annotations

from api.background_operations import BackgroundOperations
from api.errors import install_error_handlers
from api.routes import router as router
from fastapi import FastAPI
from service.llm_client_service import LLMRegistryFileConfig, OpenAIClientService
from service.workspace import Workspace

__all__ = [
    "create_default_download_status",
    "create_default_upload_status",
    "initialize_app_state",
    "install_error_handlers",
    "router",
]


def create_default_download_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "library_id": None,
        "library_type": None,
        "output_file": None,
        "item_count": None,
        "message": "No downloads have been requested yet.",
    }


def create_default_upload_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "item_count": None,
        "message": "No uploads have been requested yet.",
    }


def initialize_app_state(app: FastAPI, registry_config: LLMRegistryFileConfig) -> None:
    app.state.download_status = create_default_download_status()
    app.state.upload_status = create_default_upload_status()
    app.state.operations = BackgroundOperations()
    app.state.llm_client_service = OpenAIClientService(registry_config=registry_config)
    # Each request builds its own Workspace from the environment; tests replace this factory.
    app.state.workspace = lambda: Workspace.from_env(app.state.llm_client_service)
