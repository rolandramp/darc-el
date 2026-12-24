from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
from django.conf import settings
from django.shortcuts import render

from webapp.analysis_views import _call
from webapp.health import service_health, ui_health

# Longer than the backend's Neo4j driver keeps retrying when its attempts fail at once (30 s, plus
# a last pause of up to 38 s): without Neo4j the backend still lists the Documents, but only then.
NUMBERS_TIMEOUT_SECONDS = 90.0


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
        "active_page": active_page,
    }


def home(request):
    context = _base_context(active_page="home")
    return render(request, "webapp/index.html", context)


def _number(label: str, answer: tuple[Any, str | None], count: Callable[[Any], int]) -> dict:
    """One number of the "At a glance" card: `count` of the payload, or why there is none."""
    payload, error = answer
    return {"label": label, "value": None if error else count(payload), "error": error}


def home_numbers(request):
    """The entry page's "At a glance" card."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        documents, runs = pool.map(
            lambda endpoint: _call("GET", endpoint, timeout=NUMBERS_TIMEOUT_SECONDS),
            ("/documents", "/analysis/runs"),
        )
    numbers = [
        _number("Documents", documents, lambda payload: payload["count"]),
        _number(
            "Ground Truth Documents",
            documents,
            lambda payload: sum(1 for row in payload["documents"] if row["in_ground_truth"]),
        ),
        _number(
            "Completed Analysis Runs",
            runs,
            lambda payload: sum(1 for run in payload["runs"] if run["state"] == "completed"),
        ),
    ]
    return render(request, "webapp/_home_numbers.html", {"numbers": numbers})


def monitor(request):
    """The page without any state: its script loads the two cards below, each by itself."""
    context = _base_context(active_page="monitor")
    context["backend_base_url"] = settings.BACKEND_BASE_URL
    context["langfuse_ui_url"] = settings.LANGFUSE_UI_URL
    return render(request, "webapp/monitor.html", context)


def monitor_services(request):
    """The Monitor page's Service Health card."""
    services = [ui_health(), *service_health()]
    context = {
        "services": services,
        "services_up": sum(1 for service in services if service.state == "up"),
        "langfuse_ui_url": settings.LANGFUSE_UI_URL,
    }
    return render(request, "webapp/_monitor_services.html", context)


def monitor_models(request):
    """The Monitor page's Model Registry card."""
    # /llm/status probes every Provider (5 s timeout each, in parallel).
    with httpx.Client(timeout=15.0) as client:
        llm_payload, llm_error = _fetch_json(client, "/llm/status")
    context = {"llm_payload": llm_payload, "llm_error": llm_error}
    return render(request, "webapp/_monitor_models.html", context)
