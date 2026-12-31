# llama.cpp servers

One Dockerfile builds the three llama.cpp services in `compose.yml`. Each is a
thin wrapper around the upstream `ghcr.io/ggml-org/llama.cpp` image, and the
service's `command` picks the model.

| Service | Variant | Host port | Model |
| --- | --- | --- | --- |
| `darc-el-llama-cpp-backend` (profile `llamacpp`) | `server-cuda` | 1235 | Ministral 3 3B Instruct |
| `darc-el-ocr-backend` (profile `ocr`) | `server-cuda` | 8200 | OvisOCR3 |
| `darc-el-embed-backend` | `server` (CPU) | 8201 | Nomic Embed v1.5 |

Each service sets `LLAMA_CPP_VARIANT` as a build arg in `compose.yml`. The arg
has no default, so a service that leaves it out fails to build.
`server-cuda` is CUDA 12 (the same image as `server-cuda12`).

## Bumping llama.cpp

All three services run the same llama.cpp release, pinned by
`ARG LLAMA_CPP_VERSION` in `Dockerfile`. It is currently `v1.2.0`
(commit `7b923e6`, build b13368). The pin is in no other place.

1. Change `LLAMA_CPP_VERSION` in `Dockerfile`. Upstream image tags follow
   `<variant>-vX.Y.Z`, for example `server-cuda-v1.2.0` and `server-v1.2.0`.
   Check that both exist in the
   [package list](https://github.com/ggml-org/llama.cpp/pkgs/container/llama.cpp).
2. Rebuild all three:

   ```bash
   docker compose --profile llamacpp --profile ocr build \
     darc-el-llama-cpp-backend darc-el-ocr-backend darc-el-embed-backend
   ```

3. Re-check OCR output. Upstream support for new architectures can regress
   between releases (see the OCR flags below).

To try another release for one build without changing the pin:
`docker compose build --build-arg LLAMA_CPP_VERSION=vX.Y.Z <service>`.

## Build standalone

```bash
docker build --build-arg LLAMA_CPP_VARIANT=server-cuda -t darc-el-llama-cpp-gpu dockerimage/llama-cpp
docker build --build-arg LLAMA_CPP_VARIANT=server      -t darc-el-llama-cpp-cpu dockerimage/llama-cpp
```

## Chat: Ministral

```bash
docker run --rm -p 1235:8080 --gpus all darc-el-llama-cpp-gpu \
  -hf mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M --port 8080 --host 0.0.0.0
```

## OCR: OvisOCR3

Runs [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) as an
OpenAI-compatible multimodal server.

OvisOCR3 is a 0.8B Qwen3.5 vision-language model for OCR and document
understanding. llama.cpp loads it as a text model (`qwen35` architecture) plus a
vision projector (`mmproj`, `qwen3vl_merger` projector type), which is loaded
at runtime.

### Model

`prithivMLmods/ATH-MaaS-OvisOCR3-GGUF` is used by default because it carries a
single `mmproj` file, so llama.cpp's `--mmproj-auto` resolution is unambiguous.
`mradermacher/OvisOCR3-GGUF` also works but ships two projectors
(`mmproj-Q8_0`, `mmproj-f16`), which requires an explicit `--mmproj` path.

| File | Size |
| --- | --- |
| `OvisOCR3.Q4_K_M.gguf` | ~529 MB |
| `OvisOCR3.mmproj-bf16.gguf` | ~207 MB |

Both are cached in the `darc-el-ocr-models` volume on first start.

### Required flags

| Flag | Why |
| --- | --- |
| `--no-mmproj-offload` | Works around llama.cpp issue #29629: CUDA flash attention produces degraded vision embeddings for Qwen3.5/Qwen3-VL, which changes OCR output on table-heavy pages. Running the 101M vision tower on CPU matches the reference to ~0.2%. |
| `--jinja` | Enables the Qwen3.5 chat template so multimodal placeholders are rendered correctly. |
| `-c 32768` | A dense page can consume up to `--image-max-tokens` image tokens plus a long generation. |
| `--image-min-tokens 1024` | llama.cpp warns that Qwen-VL grounding accuracy degrades below 1024 image tokens. |
| `--image-max-tokens 4096` | Caps the dynamic-resolution image token budget so one page cannot exhaust the context. |

Do not remove `--no-mmproj-offload` as an optimisation. Accuracy measured in
issue #29629 degraded by 3.5% mean relative embedding error and up to 0.64
worst-token cosine with CUDA flash attention enabled.

### Run standalone

```bash
docker run --rm --gpus all -p 8200:8080 \
  -v darc-el-ocr-models:/root/.cache/llama.cpp \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-llama-cpp-gpu \
  -hf prithivMLmods/ATH-MaaS-OvisOCR3-GGUF:Q4_K_M \
  --no-mmproj-offload --jinja -c 32768 --image-max-tokens 4096 \
  --port 8080 --host 0.0.0.0
```

Then check readiness:

```bash
curl -f http://localhost:8200/health
```

### Smoke test

The task prompts live in the model repository under `prompts/`. A request that
mirrors the backend's `POST /ocr` call looks like this:

```bash
PROMPT=$(uv run --no-project python -c "import json;print(json.dumps(open('prompts/document_markdown.txt').read()))")
IMG=$(base64 -w0 page.png)

curl -s http://localhost:8200/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"ATH-MaaS/OvisOCR3-GGUF:Q4_K_M\",
    \"messages\": [{\"role\":\"user\",\"content\":[
      {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,${IMG}\"}},
      {\"type\":\"text\",\"text\":${PROMPT}}
    ]}],
    \"max_tokens\": 16384,
    \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }"
```

`chat_template_kwargs.enable_thinking=false` matches the reference inference
recipe. Leaving thinking enabled makes the model emit reasoning text before the
transcription.

## Embeddings: Nomic Embed

Runs [`nomic-ai/nomic-embed-text-v1.5-GGUF`](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)
as an OpenAI-compatible embeddings server. This replaces the Ollama container as
the default embedding provider; Ollama is kept as an optional `ollama` profile
fallback.

It uses the **CPU-only** `server` variant. The model is a 137M-parameter BERT
encoder, so it does not need the GPU. The RTX 4070 Laptop only has ~600 MiB free
while the Ministral server (27,648-token unified KV cache) and OCR are running,
so adding even a small embedding model to the GPU risks spilling to shared
memory.

### Model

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

### Required flags

| Flag | Why |
| --- | --- |
| `--embedding` | Restricts the server to the embedding endpoint. |
| `--pooling mean` | Nomic Embed uses mean pooling. |
| `-c 2048` | Matches the default context of these GGUF files; larger chunks would be truncated. |
| `-b 2048` | Allows a full 2,048-token input in one logical batch. |
| `-ub 2048` | The physical batch must hold a whole input for a non-causal encoder. |
| `-t 6` | Caps CPU threads so bulk ingestion does not starve Neo4j and the backend. |

`--embd-normalize` is left at its default (L2 norm), which is what Nomic Embed
expects.

### Task prefixes

Nomic Embed requires task instruction prefixes:

- Indexed chunks: `search_document: <text>`
- Search queries: `search_query: <text>`

Omitting the prefixes silently degrades retrieval quality. The backend applies
them in `darc-el-backend/src/darc-el/indexing/embedding.py`, the one
place that calls this server: Indexing (`POST /renditions/index`) embeds Chunks
and the Retrieval Method embeds its queries. Do not call the endpoint from elsewhere without going through
`EmbeddingService`.

### Run standalone

```bash
docker run --rm -p 8201:8080 \
  -v darc-el-llamacpp-models:/root/.cache/llama.cpp \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-llama-cpp-cpu \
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
