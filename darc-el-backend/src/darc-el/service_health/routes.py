"""The Service Health route: what the Monitor page shows."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request

from .health import service_health

router = APIRouter()


@router.get(
    "/services/health",
    summary="Health and version of every service",
    description=(
        "Probes every service in the compose stack now (3 s each, in parallel) and returns, in "
        "the Monitor page's order, each one's state (`up`, `loading`, `down`, `not running` or "
        "`unreachable`), a detail and the version it reports, or null. The Backend API row "
        "describes this server and costs no request."
    ),
    response_description="Every service with its name, url, profile, state, detail and version.",
)
def get_service_health(request: Request) -> dict[str, list[dict[str, Any]]]:
    state = request.app.state
    transport = getattr(state, "service_health_transport", None)
    services = service_health(state.llm_client_service, transport=transport)
    return {"services": [asdict(service) for service in services]}
