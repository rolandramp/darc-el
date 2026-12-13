from __future__ import annotations

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI
from pydantic import ValidationError

if TYPE_CHECKING:
    from infra.llm import LLMRegistryFileConfig

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


@asynccontextmanager
async def lifespan(app: FastAPI):
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(dotenv_path=repo_root / ".env", override=False)
    yield


from infra.version import backend_version  # noqa: E402  (needs PACKAGE_ROOT on sys.path)

app = FastAPI(title="DARC-EL Service API", version=backend_version(), lifespan=lifespan)


def routers() -> list[APIRouter]:
    """Every router the server offers: each slice's routes and the `infra` routes."""
    from analysis.routes import router as analysis_routes  # type: ignore[import-not-found]
    from benchmark.routes import router as benchmark_routes  # type: ignore[import-not-found]
    from corpus.routes import router as corpus_routes  # type: ignore[import-not-found]
    from corpus_analysis.routes import (  # type: ignore[import-not-found]
        router as corpus_analysis_routes,
    )
    from ground_truth.routes import router as ground_truth_routes  # type: ignore[import-not-found]
    from indexing.routes import router as indexing_routes  # type: ignore[import-not-found]
    from infra.routes import router as infra_routes  # type: ignore[import-not-found]
    from pipeline.routes import router as pipeline_routes  # type: ignore[import-not-found]
    from text_extraction.routes import (  # type: ignore[import-not-found]
        router as text_extraction_routes,
    )

    return [
        infra_routes,
        corpus_routes,
        text_extraction_routes,
        indexing_routes,
        analysis_routes,
        ground_truth_routes,
        benchmark_routes,
        corpus_analysis_routes,
        pipeline_routes,
    ]


def configure_app(app: FastAPI) -> None:
    from infra.errors import install_error_handlers  # type: ignore[import-not-found]

    for router in routers():
        app.include_router(router)
    install_error_handlers(app)


configure_app(app)


def initialize_app_state(app: FastAPI, registry_config: LLMRegistryFileConfig) -> None:
    """The server's state: upload status, the Background Operation runner, the LLM clients and
    the factory that builds each request's Workspace."""
    from corpus.routes import default_upload_status  # type: ignore[import-not-found]
    from infra.background_operations import BackgroundOperations  # type: ignore[import-not-found]
    from infra.llm import OpenAIClientService  # type: ignore[import-not-found]
    from text_extraction.routes import start_text_extraction  # type: ignore[import-not-found]
    from workspace import Workspace  # type: ignore[import-not-found]

    app.state.upload_status = default_upload_status()
    app.state.operations = BackgroundOperations()
    # An upload may start Text Extraction; the Corpus routes can't import that slice.
    app.state.start_text_extraction = start_text_extraction
    app.state.llm_client_service = OpenAIClientService(registry_config=registry_config)
    # Each request builds its own Workspace from the environment; tests replace this factory.
    app.state.workspace = lambda: Workspace.from_env(app.state.llm_client_service)


def build_parser() -> argparse.ArgumentParser:
    default_llm_config_path = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"
    parser = argparse.ArgumentParser(description="Run the DARC-EL service API")
    parser.add_argument(
        "--llm-config-path",
        default=str(default_llm_config_path),
        help="Path to the llm_models.yaml file",
    )
    return parser


def load_llm_registry_config(config_path: str) -> LLMRegistryFileConfig:
    from infra.llm import LLMRegistryFileConfig

    path = Path(config_path)
    if not path.exists():
        raise ValueError(f"LLM config file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as config_file:
            raw_config = yaml.safe_load(config_file) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML at {path}: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise ValueError(f"LLM config at {path} must be a YAML object")

    try:
        return LLMRegistryFileConfig.model_validate(raw_config)
    except ValidationError as exc:
        raise ValueError(f"Invalid LLM config at {path}: {exc}") from exc


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        print(f"Missing required environment variable: {name}")
        sys.exit(1)
    return value


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    registry_config = load_llm_registry_config(args.llm_config_path)

    initialize_app_state(app, registry_config=registry_config)

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
