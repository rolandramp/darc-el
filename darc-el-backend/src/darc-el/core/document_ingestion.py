from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    index: int
    text: str
    # Set by EmbeddingService before the chunk is written to Neo4j.
    embedding: list[float] | None = None


class DocumentIngestionRecord(BaseModel):
    file_name: str
    content_type: str
    source_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    text: str = ""
    chunks: list[DocumentChunk] = Field(default_factory=list)
    parser_name: str = ""

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem
