"""The settings files of the llama.cpp routers, made from the Model Registry.

A Provider with `router: true` is a llama.cpp server started with `--models-preset`: it loads the
model a request names, with the options that its settings file, `<provider>.ini`, gives the model.
The backend owns these files. llama.cpp reads one when it starts and when it is asked to reload;
it refuses the whole file when it does not know an option.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import httpx
from infra.errors import NotConfigured
from infra.files import write_atomically
from infra.llm import (
    ApiKey,
    LLMRegistryFileConfig,
    OpenAIClientService,
    ProviderDefinition,
    normalize_base_url,
)
from infra.llm_probe import auth_headers, error_detail
from infra.llm_registry import LlmRegistryFile
from infra.probe_client import probe_client

# A reload answers once a model whose settings changed has stopped, but a router that is not there
# shows at once.
RELOAD_TIMEOUT = httpx.Timeout(60.0, connect=5.0)

logger = logging.getLogger(__name__)


class RouterRefused(ValueError):
    """A router answered a reload with an error: llama.cpp's message."""


def _section(config: LLMRegistryFileConfig, model_name: str) -> str:
    model = config.models[model_name]
    settings = dict(model.server or {})
    if not model.states_its_source:
        settings["hf-repo"] = model_name
    if model_name in config.default_names():
        settings["load-on-startup"] = "true"
    lines = [f"{key} = {value}\n" for key, value in sorted(settings.items())]
    return f"\n[{model_name}]\n{''.join(lines)}"


def router_files(config: LLMRegistryFileConfig) -> dict[str, bytes]:
    """The settings file of every router, by Provider name. Sorted, so that an order changed in
    the registry changes no file and stops no model."""
    return {
        name: (
            "version = 1\n"
            + "".join(_section(config, model) for model in sorted(config.models_of(name)))
        ).encode("utf-8")
        for name, provider in config.providers.items()
        if provider.router
    }


def router_file_path(folder: Path, provider: str) -> Path:
    return folder / f"{provider}.ini"


def read_router_file(folder: Path, provider: str) -> bytes | None:
    """None when there is no file yet. Raises OSError for one that can't be read."""
    try:
        return router_file_path(folder, provider).read_bytes()
    except FileNotFoundError:
        return None


def _sections(text: bytes | None) -> dict[str, str]:
    """Each model's lines in a settings file."""
    blocks = (text or b"").decode("utf-8", errors="replace").split("\n[")[1:]
    return {model: lines for model, _, lines in (block.partition("]\n") for block in blocks)}


def changed_sections(old: bytes | None, new: bytes | None) -> list[str]:
    """The models whose section in the old file is different or gone in the new one. A router
    stops such a model when it reloads the file; an added one disturbs nothing."""
    after = _sections(new)
    return [model for model, lines in _sections(old).items() if after.get(model) != lines]


def changed_router_files(folder: Path, files: dict[str, bytes]) -> dict[str, bytes]:
    """Those of `files` that are not in the folder with the same content."""

    def stored(provider: str) -> bytes | None:
        try:
            return read_router_file(folder, provider)
        except OSError:
            return None

    return {provider: text for provider, text in files.items() if stored(provider) != text}


def reload_router(provider: ProviderDefinition, key: ApiKey, client: httpx.Client) -> None:
    """Make a router read its settings file again. Raises RouterRefused with llama.cpp's
    message when it answers with an error, and lets httpx's error through when it can't be reached."""
    root = normalize_base_url(provider.base_url).removesuffix("/v1")
    response = client.get(f"{root}/models", params={"reload": "1"}, headers=auth_headers(key))
    if not response.is_success:
        raise RouterRefused(error_detail(response) or f"status {response.status_code}")


def reload_registered_router(service: OpenAIClientService, name: str, client: httpx.Client) -> None:
    """`reload_router` for a router of the registry. Raises NotConfigured, without a call, when it
    lacks the API key it needs."""
    if not service.is_configured(name):
        raise NotConfigured("it needs an API key")
    reload_router(service.providers[name], service.api_key(name), client)


def update_routers_at_start(
    registry_file: LlmRegistryFile,
    service: OpenAIClientService,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Write the settings files that differ and reload their routers, without waiting for them:
    a router may be down, or still starting. Failures are logged, never raised; the next save of
    the registry asks such a router again."""
    folder = registry_file.routers_folder
    unconfirmed = registry_file.unconfirmed_router_files
    for name, text in changed_router_files(folder, router_files(service.registry_config)).items():
        try:
            before = read_router_file(folder, name)
            write_atomically(router_file_path(folder, name), text)
        except OSError as exc:
            logger.warning("The settings file of the router '%s' was not written: %s", name, exc)
            continue
        earlier = unconfirmed[name] = [before]
        threading.Thread(
            target=_reload_or_log,
            args=(name, earlier, unconfirmed, service, transport),
            name=f"reload-{name}",
            daemon=True,
        ).start()


def _reload_or_log(
    name: str,
    earlier: list[bytes | None],
    unconfirmed: dict[str, list[bytes | None]],
    service: OpenAIClientService,
    transport: httpx.BaseTransport | None,
) -> None:
    try:
        with probe_client(RELOAD_TIMEOUT, transport) as client:
            reload_registered_router(service, name, client)
        if unconfirmed.get(name) is earlier:  # not when a save has written the file since
            del unconfirmed[name]
    except Exception as exc:  # the thread's last stop, e.g. an unusable URL
        logger.warning(
            "The router '%s' has a new settings file but did not reload it: %s",
            name,
            str(exc) or type(exc).__name__,
        )
