from __future__ import annotations

from typing import Any

import httpx
from django.conf import settings
from django.shortcuts import render

from webapp.health import check_all


def _fetch_json(client: httpx.Client, endpoint: str) -> tuple[dict[str, Any] | None, str | None]:
    url = f"{settings.BACKEND_BASE_URL}{endpoint}"
    try:
        response = client.get(url)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return None, f"Unexpected response format from {endpoint}"
        return data, None
    except Exception as exc:
        return None, str(exc)


def _base_context(active_page: str) -> dict[str, Any]:
    return {
        "backend_base_url": settings.BACKEND_BASE_URL,
        "active_page": active_page,
    }


def home(request):
    context = _base_context(active_page="home")
    return render(request, "webapp/index.html", context)


def monitor(request):
    services = check_all()
    backend = next((s for s in services if s.url == settings.SERVICE_HEALTH_URLS["backend"]), None)
    # /llm/status probes every Provider (5 s timeout each, in parallel).
    with httpx.Client(timeout=15.0) as client:
        llm_payload, llm_error = _fetch_json(client, "/llm/status")

    context = _base_context(active_page="monitor")
    context.update(
        {
            "services": services,
            "ui_version": settings.UI_VERSION,
            "backend_version": backend.version if backend and backend.version else None,
            "services_up": sum(1 for service in services if service.state == "up"),
            "llm_payload": llm_payload,
            "llm_error": llm_error,
            "langfuse_ui_url": settings.LANGFUSE_UI_URL,
        }
    )
    return render(request, "webapp/moitor.html", context)

