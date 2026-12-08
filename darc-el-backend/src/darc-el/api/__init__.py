from __future__ import annotations

import threading

from api.routes import router as router
from fastapi import FastAPI
from service.llm_client_service import LLMRegistryFileConfig, OpenAIClientService

__all__ = [
    "create_default_analysis_status",
    "create_default_download_status",
    "create_default_extraction_status",
    "create_default_index_status",
    "create_default_pipeline_status",
    "create_default_upload_status",
    "initialize_app_state",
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


def create_default_extraction_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "message": "No extraction has been requested yet.",
    }


def create_default_index_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "message": "No Indexing has been requested yet.",
    }


def create_default_analysis_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "message": "No Analysis Run has been started yet.",
    }


def create_default_pipeline_status() -> dict[str, object | None]:
    return {
        "state": "idle",
        "updated_at": None,
        "message": "No pipeline has been started yet.",
    }


def initialize_app_state(app: FastAPI, registry_config: LLMRegistryFileConfig) -> None:
    app.state.download_status = create_default_download_status()
    app.state.upload_status = create_default_upload_status()
    app.state.extraction_status = create_default_extraction_status()
    app.state.index_status = create_default_index_status()
    app.state.analysis_status = create_default_analysis_status()
    app.state.analysis_cancel = threading.Event()
    app.state.pipeline_status = create_default_pipeline_status()
    app.state.pipeline_cancel = threading.Event()
    app.state.llm_client_service = OpenAIClientService(registry_config=registry_config)
