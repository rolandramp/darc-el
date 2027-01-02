"""Provider Status: whether each Provider can be used now, found by asking it for its models.

In order: a Provider that needs a key and has none is `not configured` and is not called; one
whose `GET {base_url}/models` fails is `unreachable`; otherwise it is `available`, and the
model names it lists are suggestions for the registry. Probing happens on request only (page
load, Test button), never in the background.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import httpx
from infra.llm import ApiKey, OpenAIClientService, ProviderDefinition, normalize_base_url
from infra.probe_client import probe_client
from pydantic import BaseModel, Field

ProviderState = Literal["available", "unreachable", "not configured"]
PROBE_TIMEOUT_SECONDS = 5.0
# Anthropic's own /v1/models wants x-api-key and a version; other servers ignore both.
ANTHROPIC_VERSION = "2023-06-01"


class ProviderProbe(BaseModel):
    state: ProviderState
    detail: str = ""
    listed_models: list[str] = Field(default_factory=list)
    listing: bool = Field(default=False, description="Whether the endpoint returned a model list.")


def auth_headers(key: ApiKey) -> dict[str, str]:
    if not key.value:
        return {}
    return {
        "Authorization": f"Bearer {key.value}",
        "x-api-key": key.value,
        "anthropic-version": ANTHROPIC_VERSION,
    }


def error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except Exception:
        return (response.text or response.reason_phrase or "").strip()[:200]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:200]
        if isinstance(error, str):
            return error[:200]
        if payload.get("detail"):
            return str(payload["detail"])[:200]
    return str(payload)[:200]


def listed_model_names(payload: Any) -> list[str] | None:
    """Model ids from an OpenAI-style `{"data": [{"id": ...}]}` (Ollama's `models` too)."""
    if not isinstance(payload, dict):
        return None
    entries = payload.get("data")
    if not isinstance(entries, list):
        entries = payload.get("models")
    if not isinstance(entries, list):
        return None
    names = []
    for entry in entries:
        if isinstance(entry, dict):
            name = entry.get("id") or entry.get("name") or entry.get("model")
        else:
            name = entry if isinstance(entry, str) else None
        if name:
            names.append(str(name))
    return sorted(set(names))


def probe_provider(
    provider: ProviderDefinition, key: ApiKey, client: httpx.Client
) -> ProviderProbe:
    if provider.requires_key and not key.value:
        where = f" or set {key.env_var}" if key.env_var else ""
        return ProviderProbe(
            state="not configured",
            detail=f"needs an API key: enter it on the Models page{where}",
        )
    url = f"{normalize_base_url(provider.base_url)}/models"
    try:
        response = client.get(url, headers=auth_headers(key))
    except httpx.HTTPError as exc:
        hint = (
            f"; start it with `docker compose --profile {provider.profile} up`"
            if provider.profile
            else ""
        )
        return ProviderProbe(state="unreachable", detail=f"{str(exc) or type(exc).__name__}{hint}")
    if response.status_code in (401, 403):
        return ProviderProbe(
            state="unreachable",
            detail=f"rejected the API key ({response.status_code}): {error_detail(response)}",
        )
    if response.status_code == 503:
        # llama.cpp answers 503 "Loading model" until the weights are in memory.
        return ProviderProbe(state="unreachable", detail=error_detail(response) or "503")
    if not response.is_success:
        return ProviderProbe(
            state="unreachable",
            detail=f"GET /models returned {response.status_code}: {error_detail(response)}",
        )
    try:
        names = listed_model_names(response.json())
    except ValueError:
        names = None
    if names is None:
        return ProviderProbe(state="available", detail="the endpoint gave no model list")
    return ProviderProbe(state="available", listed_models=names, listing=True)


def probe_providers(
    service: OpenAIClientService,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> dict[str, ProviderProbe]:
    """Every registered Provider, probed in parallel."""
    names = list(service.providers)
    if not names:
        return {}
    with probe_client(timeout, transport) as client:
        with ThreadPoolExecutor(max_workers=min(8, len(names))) as pool:
            probes = pool.map(
                lambda name: probe_provider(service.providers[name], service.api_key(name), client),
                names,
            )
            return dict(zip(names, probes))


def registry_status(
    service: OpenAIClientService, probes: dict[str, ProviderProbe]
) -> dict[str, Any]:
    """The live registry with each Provider's status; keys only as `ApiKey.describe` shows them.

    A model's `listed` is whether its Provider lists it, or None when that is not known
    (the Provider is not available or gives no list).
    """
    providers: dict[str, Any] = {}
    for name, provider in service.providers.items():
        probe = probes.get(name) or ProviderProbe(state="unreachable", detail="not probed")
        providers[name] = {
            "base_url": normalize_base_url(provider.base_url),
            "requires_key": provider.requires_key,
            "profile": provider.profile,
            "key": service.api_key(name).describe(),
            "state": probe.state,
            "detail": probe.detail,
            "models": service.registry_config.models_of(name),
            "listed_models": probe.listed_models,
        }
    models: dict[str, Any] = {}
    for name, model in service.models.items():
        probe = probes.get(model.provider)
        known = probe is not None and probe.state == "available" and probe.listing
        models[name] = {
            "provider": model.provider,
            "role": model.role,
            "state": probe.state if probe else "unreachable",
            "listed": (name in probe.listed_models) if known and probe else None,
        }
    return {
        "default_model": service.default_model,
        "chat_model": service.chat_model or None,
        "embedding_model": service.embedding_model or None,
        "ocr_model": service.ocr_model or None,
        "providers": providers,
        "models": models,
    }
