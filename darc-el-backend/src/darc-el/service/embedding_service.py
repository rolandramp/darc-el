"""Turn chunk and query text into vectors via the configured embedding model.

The default model is Nomic Embed v1.5, served by the CPU llama.cpp container
``darc-el-embed-backend``. Nomic Embed is trained with task instruction
prefixes: indexed text must start with ``search_document: `` and search text
with ``search_query: ``. Leaving them out does not raise an error, it only
degrades retrieval, so this service is the single place that applies them.
"""

from __future__ import annotations

from typing import Any, ClassVar

from core.document_ingestion import DocumentIngestionRecord
from pydantic import BaseModel, ConfigDict, Field

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def uses_nomic_prefixes(model_name: str) -> bool:
    """Return True for Nomic Embed models, which need task prefixes."""
    return "nomic-embed-text" in model_name.lower()


class EmbeddingService(BaseModel):
    """Embed documents and queries with the registry's embedding model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Inputs per request. The server runs 4 slots of 2,048 tokens; ~300-token
    # chunks in batches of 32 keep each request well under a second of work.
    default_batch_size: ClassVar[int] = 32

    model_name: str = Field(default="")
    batch_size: int = Field(default=default_batch_size, ge=1)
    client: Any | None = Field(
        default=None,
        description="Pre-built OpenAI-compatible client; takes precedence over llm_client_service.",
    )
    llm_client_service: Any | None = Field(
        default=None,
        description="Shared client registry, used to look up the embedding model client.",
    )

    def model_post_init(self, __context: Any) -> None:
        if not self.model_name and self.llm_client_service is not None:
            self.model_name = str(self.llm_client_service.embedding_model or "")
        if not self.model_name:
            raise ValueError("No embedding model configured")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts that will be stored and searched (chunks)."""
        return self._embed([self._with_prefix(DOCUMENT_PREFIX, text) for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return self._embed([self._with_prefix(QUERY_PREFIX, text)])[0]

    def embed_records(self, records: list[DocumentIngestionRecord]) -> int:
        """Set ``chunk.embedding`` on every chunk in place; return the vector count."""
        chunks = [chunk for record in records for chunk in record.chunks]
        if not chunks:
            return 0
        vectors = self.embed_documents([chunk.text for chunk in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
        return len(vectors)

    def _with_prefix(self, prefix: str, text: str) -> str:
        if not uses_nomic_prefixes(self.model_name):
            return text
        return f"{prefix}{text}"

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), self.batch_size):
            batch = inputs[start : start + self.batch_size]
            response = client.embeddings.create(model=self.model_name, input=batch)
            # The OpenAI API returns items with an index; do not assume order.
            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise RuntimeError(
                    f"Embedding server returned {len(ordered)} vectors for {len(batch)} inputs"
                )
            vectors.extend(list(item.embedding) for item in ordered)
        return vectors

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        if self.llm_client_service is None:
            raise RuntimeError("EmbeddingService needs a client or an llm_client_service")
        # Look the client up by model name: get_llama_cpp_client() would return
        # the chat model, because both are served by llama.cpp.
        return self.llm_client_service.get_client(model_name=self.model_name)
