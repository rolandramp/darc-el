# llama.cpp servers

One Dockerfile builds the three llama.cpp services in `compose.yml`. Each is a
thin wrapper around the upstream `ghcr.io/ggml-org/llama.cpp` image, started as a
**router**: its `command` names no model but a settings file, which lists the
models and their options.

| Service | Variant | Host port | Settings file in `config/llama/` | Model loaded at start |
| --- | --- | --- | --- | --- |
| `darc-el-llama-cpp-backend` (profile `llamacpp`) | `server-cuda` | 1235 | `llama_cpp.ini` | Ministral 3 3B Instruct |
| `darc-el-ocr-backend` (profile `ocr`) | `server-cuda` | 8200 | `llama_cpp_ocr.ini` | OvisOCR3 |
| `darc-el-embed-backend` | `server` (CPU) | 8201 | `llama_cpp_embed.ini` | Nomic Embed v1.5 |

Each service sets `LLAMA_CPP_VARIANT` as a build arg in `compose.yml`. The arg
has no default, so a service that leaves it out fails to build.
`server-cuda` is CUDA 12 (the same image as `server-cuda12`).

## Models and settings files

The backend writes the settings files from the Model Registry
(`config/llm_models.yaml`), one per Provider with `router: true`, named after it.
Don't edit them: they are gitignored, and the backend replaces a file that
differs when it starts or the registry is saved, and then has the router reload
it. A model's options are its `server:` block in the
registry, under llama.cpp's long option names; see
[Model Registry](../../darc-el-backend/README.md#model-registry). The reasons for
today's options are in the "Server settings" sections below.

- **The backend must start once before a llama.cpp container works**, also for
  use from the CLI only. Without its file a router exits with
  `preset file does not exist`. In compose it is restarted until the backend has
  written the file, and then comes up by itself.
- The registry's default model is loaded at start. Another model of the same
  router is loaded by the first request that names it, and replaces the loaded
  one (`--models-max 1`). A model the router doesn't know is refused.
- `GET /health` answers as soon as the router runs, not when the model is loaded
  or downloaded. `GET /models` shows each model's state under `status`, and the
  arguments it is started with.
- A router also lists models it finds in its download cache, so the embedding
  router lists Ministral: the two share a volume. Such a model runs without any
  server settings. The OCR router lists `prithivMLmods/ATH-MaaS-OvisOCR3-GGUF:Q4_K_M`
  this way, without the settings OCR needs: use the registered name.

### Who can call a router

A router has no key, and besides answering requests it deletes downloaded models
(`DELETE /models`) and downloads others (`POST /models`). So:

- The host ports are published on `127.0.0.1` only: other computers can't reach
  them. The backend uses the compose network and needs no host port.
- `--cors-origins localhost` refuses ordinary calls from other websites open in a
  browser on this computer (403). It does not stop DNS rebinding, where a website
  points its own name at `127.0.0.1`: llama.cpp accepts an `Origin` that matches
  the `Host`. Only an API key would close that.
- Programs on this computer and containers on the compose network can still make
  these calls.

Write `127.0.0.1` rather than `localhost` in URLs: Windows tries IPv6 first for
`localhost`, which costs about 2 seconds per connection.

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
   between releases (see the OCR server settings below).

To try another release for one build without changing the pin:
`docker compose build --build-arg LLAMA_CPP_VERSION=vX.Y.Z <service>`.

## Build standalone

```bash
docker build --build-arg LLAMA_CPP_VARIANT=server-cuda -t darc-el-llama-cpp-gpu dockerimage/llama-cpp
docker build --build-arg LLAMA_CPP_VARIANT=server      -t darc-el-llama-cpp-cpu dockerimage/llama-cpp
```

The "Run standalone" commands below are run from the repository root and read the
files in `config/llama/`, so the backend must have started once. In Git Bash on
Windows, run `export MSYS_NO_PATHCONV=1` first; it otherwise rewrites the paths
inside the container, and the router doesn't find its file.

## Chat: Ministral

It has no server settings: llama.cpp's defaults are used.

### Run standalone

```bash
docker run --rm --gpus all -p 127.0.0.1:1235:8080 \
  -v darc-el-llamacpp-models:/root/.cache/llama.cpp \
  -v "$PWD/config/llama:/etc/llama:ro" \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-llama-cpp-gpu \
  --models-preset /etc/llama/llama_cpp.ini --models-max 1 \
  --port 8080 --host 0.0.0.0 --cors-origins localhost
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

### Server settings

| Setting | Why |
| --- | --- |
| `mmproj-offload: 'false'` | Works around llama.cpp issue #29629: CUDA flash attention produces degraded vision embeddings for Qwen3.5/Qwen3-VL, which changes OCR output on table-heavy pages. Running the 101M vision tower on CPU matches the reference to ~0.2%. |
| `jinja: 'true'` | Enables the Qwen3.5 chat template so multimodal placeholders are rendered correctly. |
| `ctx-size: '32768'` | A dense page can consume up to `image-max-tokens` image tokens plus a long generation. |
| `image-min-tokens: '1024'` | llama.cpp warns that Qwen-VL grounding accuracy degrades below 1024 image tokens. A 200 DPI page lands near 3800, so this only lifts very small inputs and never conflicts with the 4096 cap. |
| `image-max-tokens: '4096'` | Caps the dynamic-resolution image token budget so one page cannot exhaust the context. |

Do not remove `mmproj-offload: 'false'` as an optimisation. Accuracy measured in
issue #29629 degraded by 3.5% mean relative embedding error and up to 0.64
worst-token cosine with CUDA flash attention enabled.

### Run standalone

```bash
docker run --rm --gpus all -p 127.0.0.1:8200:8080 \
  -v darc-el-ocr-models:/root/.cache/llama.cpp \
  -v "$PWD/config/llama:/etc/llama:ro" \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-llama-cpp-gpu \
  --models-preset /etc/llama/llama_cpp_ocr.ini --models-max 1 \
  --port 8080 --host 0.0.0.0 --cors-origins localhost
```

Then check that the model's `status` is `loaded`:

```bash
curl -s http://127.0.0.1:8200/models
```

### Smoke test

The task prompts live in the model repository under `prompts/`. A request that
mirrors the backend's `POST /ocr` call looks like this:

```bash
PROMPT=$(uv run --no-project python -c "import json;print(json.dumps(open('prompts/document_markdown.txt').read()))")
IMG=$(base64 -w0 page.png)

curl -s http://127.0.0.1:8200/v1/chat/completions \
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

### Server settings

| Setting | Why |
| --- | --- |
| `embedding: 'true'` | Restricts the server to the embedding endpoint. |
| `pooling: mean` | Nomic Embed uses mean pooling. |
| `ctx-size: '2048'` | Matches the default context of these GGUF files; larger chunks would be truncated. |
| `batch-size: '2048'` | Allows a full 2,048-token input in one logical batch. |
| `ubatch-size: '2048'` | The physical batch must hold a whole input for a non-causal encoder. Otherwise llama.cpp caps the logical batch at the default physical one (512) and warns. |
| `threads: '6'` | Half the physical cores, so bulk ingestion does not starve Neo4j and the backend. Measured: about 2,900 tokens/s at 12 threads. |

`embd-normalize` is left at its default (L2 norm), which is what Nomic Embed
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
docker run --rm -p 127.0.0.1:8201:8080 \
  -v darc-el-llamacpp-models:/root/.cache/llama.cpp \
  -v "$PWD/config/llama:/etc/llama:ro" \
  -e HF_HOME=/root/.cache/llama.cpp \
  darc-el-llama-cpp-cpu \
  --models-preset /etc/llama/llama_cpp_embed.ini --models-max 1 \
  --port 8080 --host 0.0.0.0 --cors-origins localhost
```

Then check that the model's `status` is `loaded`, and the dimensions:

```bash
curl -s http://127.0.0.1:8201/models
curl -s http://127.0.0.1:8201/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0","input":["search_document: test"]}'
```

The response contains one embedding with 768 values.
