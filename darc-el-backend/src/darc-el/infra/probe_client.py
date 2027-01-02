"""The HTTP client that probes use to ask whether a service is there."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable
from typing import Any

import httpx

# Docker answers for a running container in about a millisecond.
CONTAINER_LOOKUP_SECONDS = 0.5


def _refuse_slow_container_lookup(request: httpx.Request) -> None:
    """ConnectError when the host is a container's name that is not found in time.

    Docker passes the name of a container that is not running on to outside DNS servers, which can
    take seconds to refuse it, and httpx's timeout does not cover the lookup. Only names without a
    dot are held to the limit: an internet host's lookup may be slow and still succeed.
    """
    host = request.url.host
    if "." in host or ":" in host or host == "localhost":
        return
    found: list[bool] = []

    def look_up() -> None:
        try:
            socket.getaddrinfo(host, request.url.port)
            found.append(True)
        except OSError:
            found.append(False)

    # A lookup can't be cancelled. A daemon thread is left to finish by itself.
    lookup = threading.Thread(target=look_up, name=f"lookup-{host}", daemon=True)
    lookup.start()
    lookup.join(CONTAINER_LOOKUP_SECONDS)
    if not found or not found[0]:
        raise httpx.ConnectError(f"no running container is named {host}", request=request)


def probe_client(
    timeout: float | httpx.Timeout, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    """A client for probes, which gives up soon on a container that is not running. With a
    `transport` of its own, as tests give, no host name is looked up."""
    hooks: list[Callable[..., Any]] = [_refuse_slow_container_lookup] if transport is None else []
    return httpx.Client(transport=transport, timeout=timeout, event_hooks={"request": hooks})
