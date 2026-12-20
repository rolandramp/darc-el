"""Health of every service in the DARC-EL compose stack, this UI included.

The backend probes each service (`GET /services/health`); the UI only shows its rows
and adds its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
from django.conf import settings

BACKEND_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class ServiceHealth:
    name: str
    url: str | None  # None: not probed over HTTP (the UI's and the backend's own rows)
    profile: str | None
    state: str  # up | loading | down | not running | unreachable | unknown
    detail: str
    version: str | None = None  # None: the service reports none, or its state is unknown

    @property
    def badge(self) -> str:
        if self.state == "up":
            return "status-ok"
        if self.state in ("loading", "not running", "unknown"):
            return "status-warn"
        return "status-fail"


# The backend's rows, by name and compose profile, shown when it cannot be asked.
BACKEND_SERVICE = "Backend API"
BACKEND_SERVICES: list[tuple[str, str | None]] = [
    (BACKEND_SERVICE, None),
    ("Neo4j Knowledge Graph", None),
    ("Embedding Server (llama.cpp)", None),
    ("Chat LLM (llama.cpp)", "llamacpp"),
    ("OCR Server (llama.cpp)", "ocr"),
    ("Ollama", "ollama"),
    ("Chat LLM (Strata)", "strata"),
    ("Langfuse (tracing)", "langfuse"),
]


def service_health() -> list[ServiceHealth]:
    """Every service but this UI, as the backend reports it now.

    With the backend unreachable, its row says why and every other row is `unknown`.
    """
    url = f"{settings.BACKEND_BASE_URL}/services/health"
    try:
        with httpx.Client(timeout=BACKEND_TIMEOUT_SECONDS) as client:
            response = client.get(url)
        response.raise_for_status()
        return [_from_row(row) for row in response.json()["services"]]
    except Exception as exc:
        return _backend_unreachable(str(exc) or type(exc).__name__)


def _from_row(row: dict[str, Any]) -> ServiceHealth:
    return ServiceHealth(
        name=str(row["name"]),
        url=row.get("url"),
        profile=row.get("profile"),
        state=str(row["state"]),
        detail=str(row.get("detail") or ""),
        version=row.get("version"),
    )


def _backend_unreachable(error: str) -> list[ServiceHealth]:
    return [
        ServiceHealth(name, None, profile, "unreachable", error)
        if name == BACKEND_SERVICE
        else ServiceHealth(name, None, profile, "unknown", "Backend unreachable")
        for name, profile in BACKEND_SERVICES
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
