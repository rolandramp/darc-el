"""Service Health: the state and live version of every service in the compose stack.

Probes Neo4j, the model servers and Langfuse over HTTP, each with its own version source, and
adds the backend's own row without probing itself. The Monitor page shows the result. Imports
only `infra`; no slice imports it. Its HTTP route is in `service_health.routes`.
"""

from __future__ import annotations

from .health import (
    ServiceCheck,
    ServiceHealth,
    ServiceState,
    VersionSource,
    check_all,
    configured_checks,
    probe,
    service_health,
)

__all__ = [
    "ServiceCheck",
    "ServiceHealth",
    "ServiceState",
    "VersionSource",
    "check_all",
    "configured_checks",
    "probe",
    "service_health",
]
