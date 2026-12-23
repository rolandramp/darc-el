"""Probing each service in the compose stack for its state and the version it reports."""

from __future__ import annotations

import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import Any, Literal

import httpx
from infra.llm import OpenAIClientService
from infra.probe_client import probe_client
from infra.version import backend_version

PROBE_TIMEOUT_SECONDS = 3.0

ServiceState = Literal["up", "loading", "down", "not running", "unreachable"]
STRATA_PROVIDER = "strata"

# The host ports docker-compose publishes; the backend container overrides them with service names.
DEFAULT_HEALTH_URLS = {
    "NEO4J_HEALTH_URL": "http://localhost:7474/",
    "EMBED_HEALTH_URL": "http://localhost:8201/health",
    "LLM_HEALTH_URL": "http://localhost:1235/health",
    "OCR_HEALTH_URL": "http://localhost:8200/health",
    "OLLAMA_HEALTH_URL": "http://localhost:6543/",
    "STRATA_HEALTH_URL": "http://localhost:1236/health",
    "LANGFUSE_HEALTH_URL": "http://localhost:3000/api/public/health",
}


@dataclass(frozen=True)
class VersionSource:
    """Where a service reports its version: a JSON field, read from the health payload
    or, given a reference, from a second GET resolved against the health URL."""

    field: str = "version"
    reference: str | None = None  # e.g. "props" turns ".../health" into ".../props"
    # API key the second GET sends as `Authorization: Bearer`; kept out of reprs and logs.
    bearer: str | None = dataclass_field(default=None, repr=False)


@dataclass(frozen=True)
class ServiceCheck:
    name: str
    url: str
    profile: str | None = None  # compose profile; None means started by default
    version: VersionSource | None = VersionSource()  # None: the service reports none


@dataclass(frozen=True)
class ServiceHealth:
    name: str
    url: str | None  # None: not probed over HTTP (the backend's own row)
    profile: str | None
    state: ServiceState
    detail: str
    version: str | None = None


LLAMACPP_VERSION = VersionSource("build_info", reference="props")  # /props beside /health


def _strata_key(llm_clients: OpenAIClientService) -> str:
    """The Model Registry's Strata key, so a key saved on the Models page counts too."""
    if STRATA_PROVIDER not in llm_clients.providers:
        return ""
    return llm_clients.api_key(STRATA_PROVIDER).value


def configured_checks(
    service: OpenAIClientService, environ: Mapping[str, str] | None = None
) -> list[ServiceCheck]:
    """Every service but the backend itself, in the Monitor page's order."""
    environ = os.environ if environ is None else environ

    def url(name: str) -> str:
        return environ.get(name) or DEFAULT_HEALTH_URLS[name]

    strata_key = _strata_key(service)
    strata_version = replace(LLAMACPP_VERSION, bearer=strata_key) if strata_key else None
    return [
        ServiceCheck(
            "Neo4j Knowledge Graph", url("NEO4J_HEALTH_URL"), version=VersionSource("neo4j_version")
        ),
        ServiceCheck(
            "Embedding Server (llama.cpp)", url("EMBED_HEALTH_URL"), version=LLAMACPP_VERSION
        ),
        ServiceCheck(
            "Chat LLM (llama.cpp)",
            url("LLM_HEALTH_URL"),
            profile="llamacpp",
            version=LLAMACPP_VERSION,
        ),
        ServiceCheck(
            "OCR Server (llama.cpp)", url("OCR_HEALTH_URL"), profile="ocr", version=LLAMACPP_VERSION
        ),
        ServiceCheck(
            "Ollama",
            url("OLLAMA_HEALTH_URL"),
            profile="ollama",
            version=VersionSource(reference="api/version"),
        ),
        ServiceCheck(
            "Chat LLM (Strata)", url("STRATA_HEALTH_URL"), profile="strata", version=strata_version
        ),
        ServiceCheck("Langfuse (tracing)", url("LANGFUSE_HEALTH_URL"), profile="langfuse"),
    ]


def backend_health() -> ServiceHealth:
    """The backend's own row: up, since it is answering; nothing to probe."""
    return ServiceHealth(
        name="Backend API",
        url=None,
        profile=None,
        state="up",
        detail="Serving this request",
        version=backend_version(),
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
    headers = {"Authorization": f"Bearer {source.bearer}"} if source.bearer else None
    try:
        response = client.get(httpx.URL(check.url).join(source.reference), headers=headers)
    except Exception:
        return None
    if not response.is_success:
        return None
    return _reported_version(response, source.field)


def probe(client: httpx.Client, check: ServiceCheck) -> ServiceHealth:
    def result(state: ServiceState, detail: str, version: str | None = None) -> ServiceHealth:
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


def check_all(
    checks: list[ServiceCheck], transport: httpx.BaseTransport | None = None
) -> list[ServiceHealth]:
    """Every check probed in parallel, through one client, in the order given."""
    with probe_client(PROBE_TIMEOUT_SECONDS, transport) as client:
        with ThreadPoolExecutor(max_workers=max(len(checks), 1)) as pool:
            return list(pool.map(lambda check: probe(client, check), checks))


def service_health(
    service: OpenAIClientService,
    transport: httpx.BaseTransport | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[ServiceHealth]:
    """The backend's row, then every other service probed now."""
    return [backend_health(), *check_all(configured_checks(service, environ), transport)]
