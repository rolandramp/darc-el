"""The routes about the server itself rather than any slice: health and the Model Registry."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from infra.errors import NotFound
from infra.llm import ApiKey, OpenAIClientService, ProviderDefinition, resolve_api_key
from infra.llm_probe import (
    PROBE_TIMEOUT_SECONDS,
    probe_provider,
    probe_providers,
    registry_status,
)
from infra.llm_registry import LlmRegistryFile, registry_document, validation_message
from infra.probe_client import probe_client
from infra.registry_save import save_registry
from infra.version import backend_version
from pydantic import BaseModel, Field, ValidationError

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    description="Returns a lightweight service health indicator and the backend version.",
    response_description="Service health status and version.",
)
def health() -> dict[str, str]:
    return {"status": "ok", "version": backend_version()}


# -- Model Registry ------------------------------------------------------------------------------


class RegistrySave(BaseModel):
    registry: dict[str, Any] = Field(
        description="The whole registry, as GET /llm/registry gives it."
    )
    base_revision: str


class SecretSave(BaseModel):
    api_key: str


class ProbeRequest(BaseModel):
    """Settings to try before they are saved; each one left out is taken from the registry."""

    base_url: str | None = None
    api_key: str | None = None
    requires_key: bool | None = None


def _registry_file(request: Request) -> LlmRegistryFile:
    registry_file = getattr(request.app.state, "llm_registry_file", None)
    if registry_file is None:
        raise HTTPException(status_code=503, detail="this server has no LLM registry file")
    return registry_file


def _service(request: Request) -> OpenAIClientService:
    return request.app.state.llm_client_service


def _transport(request: Request) -> Any:
    return getattr(request.app.state, "llm_probe_transport", None)


def _reload(request: Request, registry_file: LlmRegistryFile) -> None:
    """Make the file the live registry; requests already running keep their clients."""
    request.app.state.llm_client_service = registry_file.client_service()


def _writable(action: str):
    return HTTPException(
        status_code=503,
        detail=f"cannot {action} (is config/ mounted read-only?)",
    )


def _registry_payload(registry_file: LlmRegistryFile) -> dict[str, Any]:
    config, revision = registry_file.read()
    secrets = registry_file.secrets()
    return {
        "revision": revision,
        "registry": registry_document(config),
        "keys": {
            name: resolve_api_key(name, provider, secrets).describe()
            for name, provider in config.providers.items()
        },
    }


@router.get(
    "/llm/status",
    summary="Get the Provider Status of the Model Registry",
    description=(
        "The live registry: each Provider with its status (`available`, `unreachable`, or "
        "`not configured` when it needs an API key it does not have) found by calling "
        "`GET {base_url}/models` now, and each model with whether its Provider lists it. "
        "Keys are only described (source and last four characters), never returned."
    ),
    response_description="Defaults, Providers and models with their status.",
)
def llm_status(request: Request) -> dict[str, Any]:
    service = _service(request)
    return registry_status(service, probe_providers(service, transport=_transport(request)))


@router.get(
    "/llm/registry",
    summary="Get the registry file",
    description="The registry file as saved, its revision for saving, and how each key is set.",
    responses={400: {"description": "The registry file is invalid."}},
)
def get_llm_registry(request: Request) -> dict[str, Any]:
    return _registry_payload(_registry_file(request))


@router.put(
    "/llm/registry",
    summary="Save the registry file",
    description=(
        "Replaces the whole registry and makes it live at once, without a restart. Refused, "
        "with nothing written, when the registry is invalid (for example a default model that "
        "is not registered) or when the file changed since `base_revision`. Keys of removed "
        "Providers are deleted from the secrets file.\n\n"
        "The llama.cpp routers (Providers with `router: true`) whose settings file changes reload "
        "it first. When one refuses a setting, everything is undone. One that can't be reached "
        "doesn't stop the save: `warnings` in the reply names it, and its settings are unchecked. "
        "The next save without a running operation asks it again; if it then refuses settings that "
        "an earlier save stored, that is a warning too, unless this save changes its file as well. "
        "A save that changes or removes a router's model, or moves a default model on a router, "
        "is refused while a Background Operation runs; during such a save none can start."
    ),
    responses={
        400: {"description": "The registry is invalid, or a router refused a server setting."},
        409: {
            "description": (
                "The file changed since it was loaded, another save is under way, or a running "
                "operation may be using a model that the save would stop."
            )
        },
        503: {"description": "The config folder is not writable."},
    },
)
def save_llm_registry(request: Request, payload: RegistrySave) -> dict[str, Any]:
    registry_file = _registry_file(request)
    try:
        warnings = save_registry(
            registry_file,
            payload.registry,
            payload.base_revision,
            live=_service(request),
            operations=request.app.state.operations,
            transport=_transport(request),
            go_live=lambda: _reload(request, registry_file),
        )
    except OSError as exc:
        raise _writable(f"save the registry: {exc}") from exc
    return _registry_payload(registry_file) | {"warnings": warnings}


@router.post(
    "/llm/providers/{name}/probe",
    summary="Test a Provider and list its models",
    description=(
        "Calls `GET {base_url}/models` with the Provider's key now. Fields in the body replace "
        "the saved ones for this call only, so a URL or key can be tried before it is saved; "
        "nothing is stored. For a Provider not yet registered, give `base_url`."
    ),
    responses={404: {"description": "No such Provider, and no base_url given."}},
)
def probe_llm_provider(
    request: Request, name: str, payload: ProbeRequest | None = None
) -> dict[str, Any]:
    payload = payload or ProbeRequest()
    service = _service(request)
    saved = service.providers.get(name)
    if saved is None and not payload.base_url:
        raise NotFound(f"no Provider '{name}' in the registry")
    try:
        provider = ProviderDefinition.model_validate(
            {
                "base_url": payload.base_url or (saved.base_url if saved else ""),
                "api_key": saved.api_key if saved else "",
                "requires_key": (
                    payload.requires_key
                    if payload.requires_key is not None
                    else (saved.requires_key if saved else False)
                ),
                "profile": saved.profile if saved else None,
            }
        )
    except ValidationError as exc:
        raise ValueError(validation_message(exc)) from exc
    if payload.api_key and payload.api_key.strip():
        key = ApiKey(value=payload.api_key.strip(), source="secrets")
    elif saved is not None:
        key = service.api_key(name)
    else:
        key = ApiKey()
    with probe_client(PROBE_TIMEOUT_SECONDS, _transport(request)) as client:
        probe = probe_provider(provider, key, client)
    return {"provider": name} | probe.model_dump()


@router.put(
    "/llm/providers/{name}/secret",
    summary="Set a Provider's API key",
    description=(
        "Stores the key in the secrets file (never in the registry file) and makes it live. "
        "The key is not returned, here or anywhere else."
    ),
    responses={
        404: {"description": "No such Provider."},
        503: {"description": "The config folder is not writable."},
    },
)
def set_llm_provider_secret(request: Request, name: str, payload: SecretSave) -> dict[str, Any]:
    registry_file = _registry_file(request)
    try:
        registry_file.set_secret(name, payload.api_key)
    except OSError as exc:
        raise _writable(f"write the secrets file: {exc}") from exc
    _reload(request, registry_file)
    return _registry_payload(registry_file)


@router.delete(
    "/llm/providers/{name}/secret",
    summary="Forget a Provider's API key",
    description=(
        "Removes the key from the secrets file. A `${VAR}` environment key, if set, applies again."
    ),
    responses={503: {"description": "The config folder is not writable."}},
)
def delete_llm_provider_secret(request: Request, name: str) -> dict[str, Any]:
    registry_file = _registry_file(request)
    try:
        registry_file.delete_secret(name)
    except OSError as exc:
        raise _writable(f"write the secrets file: {exc}") from exc
    _reload(request, registry_file)
    return _registry_payload(registry_file)
