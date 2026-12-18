"""How a Rendition's Text Extraction and Indexing states (from the backend's GET /documents)
are shown: the badge class and the label for each state. Shared by the Documents page and the
Analysis page's Document picker, so a new state is added in one place.
"""

from __future__ import annotations

from typing import Any

EXTRACTION_BADGES = {"exists": "status-ok", "missing": "status-warn", "failed": "status-fail"}
EXTRACTION_LABELS = {
    "exists": "extracted",
    "missing": "not extracted",
    "failed": "extraction failed",
}
INDEXING_BADGES = {
    "indexed": "status-ok",
    "not_indexed": "status-warn",
    "stale": "status-warn",
    "failed": "status-fail",
    "unknown": "status-warn",
}
INDEXING_LABELS = {
    "indexed": "indexed",
    "not_indexed": "not indexed",
    "stale": "stale",
    "failed": "failed",
    "unknown": "unknown",
}


def rendition_badges(status: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The extraction and indexing badges of one Rendition's status: {badge, label} each."""
    extraction = status.get("extraction", {}).get("state", "missing")
    indexing = status.get("indexing", {}).get("state", "unknown")
    return {
        "extraction": {
            "badge": EXTRACTION_BADGES.get(extraction, "status-warn"),
            "label": EXTRACTION_LABELS.get(extraction, extraction),
        },
        "indexing": {
            "badge": INDEXING_BADGES.get(indexing, "status-warn"),
            "label": INDEXING_LABELS.get(indexing, indexing),
        },
    }
