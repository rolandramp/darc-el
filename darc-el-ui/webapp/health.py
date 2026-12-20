"""Health of every service in the DARC-EL compose stack, this UI included.

The UI probes each other service directly instead of asking the backend, so the
Monitor page still reports Neo4j and the model servers when the backend is down.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx
from django.conf import settings

PROBE_TIMEOUT_SECONDS = 3.0


@dataclass(frozen=True)
class VersionSource:
    """Where a service reports its version: a JSON field, read from the health payload
    or, given a reference, from a second GET resolved against the health URL."""

    field: str = "version"
    reference: str | None = None  # e.g. "props" turns ".../health" into ".../props"


@dataclass(frozen=True)
class ServiceCheck:
    name: str
    url: str
    profile: str | None = None  # compose profile; None means started by default
    version: VersionSource | None = VersionSource()  # None: the service reports none


@dataclass(frozen=True)
class ServiceHealth:
    name: str
    url: str | None  # None: not probed over HTTP (the UI's own row)
    profile: str | None
    state: str  # up | loading | down | not running | unreachable
    detail: str
    version: str | None = None  # reported by services whose health payload has one

    @property
    def badge(self) -> str:
        if self.state == "up":
            return "status-ok"
        if self.state in ("loading", "not running"):
            return "status-warn"
        return "status-fail"


LLAMACPP_VERSION = VersionSource("build_info", reference="props")  # /props beside /health


def configured_checks() -> list[ServiceCheck]:
    urls = settings.SERVICE_HEALTH_URLS
    return [
        ServiceCheck("Backend API", urls["backend"]),
        ServiceCheck("Neo4j Knowledge Graph", urls["neo4j"], version=VersionSource("neo4j_version")),
        ServiceCheck("Embedding Server (llama.cpp)", urls["embed"], version=LLAMACPP_VERSION),
        ServiceCheck("Chat LLM (llama.cpp)", urls["llm"], profile="llamacpp", version=LLAMACPP_VERSION),
        ServiceCheck("OCR Server (llama.cpp)", urls["ocr"], profile="ocr", version=LLAMACPP_VERSION),
        ServiceCheck("Ollama", urls["ollama"], profile="ollama", version=VersionSource(reference="api/version")),
        ServiceCheck("Chat LLM (Strata)", urls["strata"], profile="strata", version=None),
        ServiceCheck("Langfuse (tracing)", urls["langfuse"], profile="langfuse"),
    ]


def ui_health() -> ServiceHealth:
    """This UI's own row: always up, since it is the one rendering the page; nothing to probe."""
    return ServiceHealth(
        name="DARC-EL UI",
        url=None,
        profile=None,
        state="up",
        detail="Serving this page",
        version=settings.UI_VERSION,
    )


def _error_message(response: httpx.Response) -> str:
    try:
        payload: Any = response.json()
    except Exception:
        return response.text.strip()[:200] or response.reason_phrase
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        for key in ("detail", "status", "message"):
            if payload.get(key):
                return str(payload[key])
    return str(payload)[:200]


def _reported_version(response: httpx.Response, field: str) -> str | None:
    try:
        payload: Any = response.json()
    except Exception:
        return None
    if isinstance(payload, dict) and payload.get(field):
        return str(payload[field])
    return None


def _fetch_version(client: httpx.Client, check: ServiceCheck, health: httpx.Response) -> str | None:
    """The version a healthy service reports; None on any failure, which never affects its state."""
    source = check.version
    if source is None:
        return None
    if source.reference is None:
        return _reported_version(health, source.field)
    try:
        response = client.get(httpx.URL(check.url).join(source.reference))
    except Exception:
        return None
    if not response.is_success:
        return None
    return _reported_version(response, source.field)


def probe(client: httpx.Client, check: ServiceCheck) -> ServiceHealth:
    def result(state: str, detail: str, version: str | None = None) -> ServiceHealth:
        return ServiceHealth(check.name, check.url, check.profile, state, detail, version)

    try:
        response = client.get(check.url)
    except httpx.ConnectError as exc:
        if check.profile:
            # Refused connection to an optional service: it was simply not started.
            return result("not running", f"Optional; start with --profile {check.profile}")
        return result("unreachable", str(exc))
    except Exception as exc:
        return result("unreachable", str(exc))

    if response.is_success:
        return result("up", f"HTTP {response.status_code}", _fetch_version(client, check, response))
    message = _error_message(response)
    # llama.cpp answers 503 "Loading model" until the weights are in memory.
    if response.status_code == 503 and "loading" in message.lower():
        return result("loading", message)
    return result("down", f"HTTP {response.status_code}: {message}")


def check_all(checks: list[ServiceCheck] | None = None) -> list[ServiceHealth]:
    checks = configured_checks() if checks is None else checks
    with httpx.Client(timeout=PROBE_TIMEOUT_SECONDS) as client:
        with ThreadPoolExecutor(max_workers=max(len(checks), 1)) as pool:
            return list(pool.map(lambda check: probe(client, check), checks))
