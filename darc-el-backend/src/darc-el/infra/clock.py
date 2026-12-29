"""The current time, as the backend stores and reports it."""

from __future__ import annotations

from datetime import datetime, timezone


def utc_now() -> str:
    """Now in UTC, as ISO text."""
    return datetime.now(timezone.utc).isoformat()
