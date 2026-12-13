"""Chunk cutting for the indexer: overlapping character windows over one Rendition page."""

from __future__ import annotations

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Overlapping character windows, used to cut Rendition pages into Chunks."""
    normalized = text.strip()
    if not normalized:
        return []
    pieces: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + chunk_size)
        piece = normalized[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return pieces
