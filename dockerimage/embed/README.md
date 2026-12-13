# Nomic Embed - llama.cpp Docker

Runs [`nomic-ai/nomic-embed-text-v1.5-GGUF`](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)
as an OpenAI-compatible embeddings server. This replaces the Ollama container as
the default embedding provider; Ollama is kept as an optional `ollama` profile
fallback.

The image is a thin wrapper around `ghcr.io/ggml-org/llama.cpp:server`, i.e. the
**CPU-only** llama.cpp image. The model is a 137M-parameter BERT encoder, so it
does not need the GPU. The RTX 4070 Laptop only has ~600 MiB free while the
Ministral server (27,648-token unified KV cache) and OCR are running, so adding
even a small embedding model to the GPU risks spilling to shared memory.

## Model

| Property | Value |
| --- | --- |
| GGUF | `nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0` |
| File size | ~146 MB |
| Embedding dimensions | 768 |
| Context used here | 2,048 tokens |

`Q8_0` has an MSE of 5.79e-06 versus the reference Sentence Transformers model,
effectively lossless. The GGUF files default to 2,048 tokens of context in
llama.cpp; the full 8,192-token context needs Dynamic NTK-Aware RoPE scaling,
which this server does not use. The backend chunks documents at 1,200
characters (~300 tokens), so 2,048 is ample.

## Required flags

| Flag | Why |
| --- | --- |
| `--embedding` | Restricts the server to the embedding endpoint. |
| `--pooling mean` | Nomic Embed uses mean pooling. |
| `-c 2048` | Matches the default context of these GGUF files; larger chunks would be truncated. |
| `-b 2048` | Allows a full 2,048-token input in one logical batch. |
| `-ub 2048` | The physical batch must hold a whole input for a non-causal encoder. |
| `-t 6` | Caps CPU threads so bulk ingestion does not starve Neo4j and the backend. |
| `-ub 2048` | Physical batch must hold a whole input for a non-causal encoder. |
| `-t 6` | Caps CPU threads so ingestion does not starve Neo4j and the backend. |

`--embd-normalize` is left at its default (L2 norm), which is what Nomic Embed
expects.

## Task prefixes

Nomic Embed requires task instruction prefixes:

- Indexed chunks: `search_document: <text>`
- Search queries: `search_query: <text>`

Omitting the prefixes silently degrades retrieval quality. The backend applies
them in `darc-el-backend/src/darc-el/service/embedding_service.py`, the one
place that calls this server: Indexing (`POST /renditions/index`) embeds Chunks
and the Retrieval Method embeds its queries. Do not call the endpoint from elsewhere without going through
`EmbeddingService`.

## Run standalone

```bash
docker run --rm -p 8201:8080 \
  -v darc-el-llamacpp-models:/root/.cache/llama.cpp \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-embed \
  -hf nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0 \
  --embedding --pooling mean -c 2048 -b 2048 -ub 2048 -t 6 \
  --port 8080 --host 0.0.0.0
```

Then check readiness and dimensions:

```bash
curl -f http://localhost:8201/health
curl -s http://localhost:8201/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0","input":["search_document: test"]}'
```

The response contains one embedding with 768 values.
