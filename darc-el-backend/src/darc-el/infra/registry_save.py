"""Saving the Model Registry together with the llama.cpp routers that run its models.

The routers are asked before the registry is written, because only llama.cpp knows its options: a
save with a setting that one of them refuses is undone everywhere. A router stops a running model
when the model's section in its settings file changes or goes, so such a save and a Background
Operation exclude each other.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import httpx
from infra.background_operations import BackgroundOperations
from infra.errors import Conflict
from infra.files import write_atomically
from infra.llama_routers import (
    RELOAD_TIMEOUT,
    RouterRefused,
    changed_sections,
    read_router_file,
    reload_registered_router,
    router_file_path,
    router_files,
)
from infra.llm import OpenAIClientService
from infra.llm_registry import LlmRegistryFile
from infra.probe_client import probe_client

logger = logging.getLogger(__name__)


def save_registry(
    registry_file: LlmRegistryFile,
    raw: Any,
    base_revision: str,
    *,
    live: OpenAIClientService,
    operations: BackgroundOperations,
    transport: httpx.BaseTransport | None,
    go_live: Callable[[], None],
) -> list[str]:
    """Save the registry and make the routers whose settings file changes reload it. Returns
    warnings: the routers that could not be asked, or refused settings that an earlier save left
    unchecked. Calls `go_live` once the registry is written.

    Nothing is saved when this raises: Conflict when the file changed since `base_revision`,
    another save is under way, or an operation may be using a model that would stop; ValueError
    for an invalid registry or a setting a router refuses; OSError when a file can't be written.
    """
    if not registry_file.saving.acquire(blocking=False):
        raise Conflict("another save of the registry is under way; try again when it is done")
    asked: list[str] = []
    try:
        config = registry_file.check(raw, base_revision)
        folder = registry_file.routers_folder
        new = router_files(config)
        was = router_files(live.registry_config)
        # A Provider that is no longer a router keeps its file, which its container still reads.
        gone = set(was) - set(new)
        old = {name: read_router_file(folder, name) for name in [*new, *gone]}
        changed = {name: text for name, text in new.items() if old[name] != text}
        # What a router may run now: the file in the folder, or, after a missed reload, an earlier
        # one. A deleted file says nothing about it.
        unconfirmed = registry_file.unconfirmed_router_files
        may_run = {
            name: [was.get(name) if text is None else text, *unconfirmed.get(name, [])]
            for name, text in old.items()
        }
        # Also a router that missed an earlier reload, unless that might stop a model in use.
        idle = operations.busy() is None
        reloading = [name for name in new if name in changed or (idle and name in unconfirmed)]
        stopped = list(
            dict.fromkeys(
                model
                for name in [*reloading, *gone]
                for text in may_run[name]
                for model in changed_sections(text, new.get(name))
            )
        )
        service = OpenAIClientService(registry_config=config, secrets=registry_file.secrets())
        with _without_operations(operations, stopped):
            try:
                for name, text in changed.items():
                    write_atomically(router_file_path(folder, name), text)
                unconfirmed.update({name: may_run[name] for name in reloading})
                asked = reloading
                refusals, warnings = _reload(asked, unconfirmed, service, transport)
                # Refused settings that an earlier save left unchecked are not this save's fault.
                earlier = [refusals.pop(name) for name in list(refusals) if name not in changed]
                if refusals:
                    raise ValueError("; ".join(refusals.values()))
                registry_file.save(raw, base_revision)
            except BaseException:
                _restore(folder, {name: old[name] for name in changed})
                again = [name for name in changed if name in asked]
                unconfirmed.update({name: [*may_run[name], new[name]] for name in again})
                refusals, warnings = _reload(again, unconfirmed, service, transport)
                for problem in [*refusals.values(), *warnings]:
                    logger.warning("After an undone save: %s", problem)
                raise
            go_live()
        return [*earlier, *warnings]
    finally:
        registry_file.saving.release()


def _without_operations(
    operations: BackgroundOperations, stopped: list[str]
) -> AbstractContextManager[None]:
    """Keeps operations from running meanwhile, when the save may stop a model."""
    if not stopped:
        return nullcontext()
    return operations.keep_out(
        "A save of server settings",
        f" and may be using a model that this save would stop or remove: {', '.join(stopped)}. "
        "Save again when it is done.",
    )


def _reload(
    names: list[str],
    unconfirmed: dict[str, list[bytes | None]],
    service: OpenAIClientService,
    transport: httpx.BaseTransport | None,
) -> tuple[dict[str, str], list[str]]:
    """Ask the routers, side by side, to reload their settings files, and take those that did off
    `unconfirmed`. Returns the refusals by router and which routers could not be asked, each as a
    message."""
    refusals: dict[str, str] = {}
    warnings: list[str] = []

    def ask(name: str, client: httpx.Client) -> None:
        try:
            reload_registered_router(service, name, client)
            unconfirmed.pop(name, None)
        except RouterRefused as exc:
            refusals[name] = f"The router '{name}' refused its settings: {exc}"
        except Exception as exc:  # any way a call can fail, e.g. an unusable URL
            warnings.append(
                f"The router '{name}' did not confirm its settings "
                f"({str(exc) or type(exc).__name__}), so they were not checked. If it "
                "is running, it keeps its old settings until a save reaches it or it restarts. "
                "If llama.cpp doesn't know one of the new ones, it stops at its next start and "
                "says so in its log."
            )

    if names:
        with (
            probe_client(RELOAD_TIMEOUT, transport) as client,
            ThreadPoolExecutor(max_workers=len(names)) as pool,
        ):
            for name in names:
                pool.submit(ask, name, client)
    return dict(sorted(refusals.items())), sorted(warnings)


def _restore(folder: Path, files: dict[str, bytes | None]) -> None:
    for name, text in files.items():
        path = router_file_path(folder, name)
        try:
            if text is None:
                path.unlink(missing_ok=True)
            else:
                write_atomically(path, text)
        except OSError as exc:
            logger.warning("The settings file of the router '%s' was not restored: %s", name, exc)
